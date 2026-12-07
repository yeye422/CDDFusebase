"""Frozen Decoder taps, equal-RMS finite perturbations and local JVPs."""

from collections import defaultdict

import numpy as np
import torch
from torch.nn import functional as F

from diagnose_fcsr_decoder import gradients, signed_transfer, source_specific_mask
from e2_frozen_mechanism_inputs import EPS, inputs
from rjrf_evaluation import paired_stats
from run_dcfd_frozen import quantize
from utils.fusion_metrics import FusionEvaluator

FRACTIONS = (0.01, 0.03, 0.05)


def rms(value):
    return value.float().square().mean().sqrt()


def unit(value, valid):
    x = torch.where(valid, value, 0.0)
    count = valid.sum() * x.shape[1]
    norm = (x.square().sum() / count.clamp_min(1)).sqrt()
    return x / norm.clamp_min(EPS), float(norm)


def decode(decoder, base, detail):
    return decoder(None, base, detail)[0]


def attention_matrix(qkv, mdta):
    q, k, _ = [
        F.normalize(x.reshape(x.shape[0], mdta.num_heads, -1, x.shape[-2] * x.shape[-1]), dim=-1)
        for x in qkv.chunk(3, dim=1)
    ]
    return ((q @ k.transpose(-2, -1)) * mdta.temperature).softmax(dim=-1)


def tapped(decoder, base, detail, internals=False):
    values, hooks, auxiliary = {}, [], []

    def tap(name, module, *, before=False):
        if before:
            hooks.append(module.register_forward_pre_hook(lambda _, args: values.__setitem__(name, args[0])))
        else:
            hooks.append(module.register_forward_hook(lambda _, args, result: values.__setitem__(name, result)))

    def attention(name, module):
        def hook(_, args, value):
            for head, matrix in enumerate(attention_matrix(value, module)[0].tolist()):
                auxiliary.append((name, "attention", head, matrix))

        return hook

    def gate(name):
        def hook(_, args, value):
            activation = F.gelu(value.chunk(2, dim=1)[0])
            auxiliary.append((name, "GDFN_GELU_gate_channel_mean", None, activation.mean((0, 2, 3)).tolist()))

        return hook

    tap("entry", decoder.reduce_channel)
    for i, block in enumerate(decoder.encoder_level2, 1):
        prefix = f"block{i}"
        tap(prefix + "_ln1_in", block.norm1, before=True)
        tap(prefix + "_ln1_out", block.norm1)
        tap(prefix + "_mdta_branch", block.attn)
        tap(prefix + "_mdta_residual", block.norm2, before=True)
        tap(prefix + "_ln2_out", block.norm2)
        tap(prefix + "_gdfn_branch", block.ffn)
        tap(prefix + "_out", block)
        if internals:
            hooks.extend(
                (
                    block.attn.qkv_dwconv.register_forward_hook(attention(prefix, block.attn)),
                    block.ffn.dwconv.register_forward_hook(gate(prefix)),
                )
            )
    tap("logits", decoder.output)
    tap("image", decoder.sigmoid)
    try:
        output = decode(decoder, base, detail)
    finally:
        for hook in hooks:
            hook.remove()
    return output, values, auxiliary


def projection(response, reference, valid):
    left, right = (torch.where(valid, x, 0.0) for x in (response, reference))
    denominator = right.square().sum().item()
    return float((left * right).sum()) / denominator if denominator > EPS else None


@torch.no_grad()
def scene_response(scene, pair, model, device, fractions=FRACTIONS):
    o, s, valid, optical, sar = inputs(pair, device)
    if not bool(valid.any()):
        return [], [], [], ([], [], []), "empty_valid"
    bo, do, bs, ds = model.encode_pair(o, s)
    bf, df = model.fuse_features(bo, do, bs, ds)
    decoder = model.decoder
    fused, base_taps, aux = tapped(decoder, bf, df, internals=True)
    torch.testing.assert_close(fused, model(o, s), rtol=0.0, atol=1e-6)
    optical_hat, sar_hat = (decode(decoder, *x) for x in ((bo, do), (bs, ds)))
    gs = [gradients(x) for x in (o, s)]
    masks = [source_specific_mask(gs[i], gs[1 - i], valid) for i in range(2)]
    recon = [
        (
            scene,
            name,
            float(FusionEvaluator._ssim_pair(quantize(image), source8)),
            int(mask.sum()),
            signed_transfer(grad, gradients(image), mask),
            signed_transfer(grad, gradients(fused), mask),
        )
        for name, image, source8, mask, grad in zip(
            ("O", "S"), (optical_hat, sar_hat), (optical, sar), masks, gs
        )
    ]
    moments = []
    for name, value in base_taps.items():
        if "_ln" in name or "_mdta_" in name or "_gdfn_" in name or name.endswith("_out"):
            vector = value[0, :, valid[0, 0]]
            for channel, (m, v) in enumerate(
                zip(vector.mean(1).tolist(), vector.var(1, unbiased=False).tolist())
            ):
                moments.append((scene, name, channel, m, v))
    del base_taps
    responses, effects, channel_responses = [], [], []
    stage_reference = {
        f"block{i}_{suffix}": f"block{i}_{source}"
        for i in range(1, 5)
        for suffix, source in (
            ("ln1_out", "ln1_in"),
            ("mdta_branch", "ln1_out"),
            ("mdta_residual", "ln1_in"),
            ("ln2_out", "mdta_residual"),
            ("gdfn_branch", "ln2_out"),
            ("out", "mdta_residual"),
        )
    }
    directions = []
    for i, detail in enumerate((do, ds)):
        high = detail - F.avg_pool2d(detail, 3, stride=1, padding=1, count_include_pad=False)
        reference, source_rms = unit(high, valid)

        def fused_detail(delta):
            return model.detail_fusion(do + delta if i == 0 else do, ds + delta if i == 1 else ds, bf)

        dose = 0.01 * (rms(df).item() + EPS)
        tangent = (fused_detail(reference * dose) - fused_detail(-reference * dose)) / (2 * dose)
        direction, incoming_rms = unit(tangent, valid)
        directions.append((reference, direction, source_rms, incoming_rms))

    if any(min(values[2:]) <= EPS for values in directions):
        return recon, moments, [(scene, *row) for row in aux], ([], [], []), "degenerate_direction"
    for name, (ref_base, ref_detail), (ref_direction, direction, source_rms, incoming_rms) in zip(
        ("O", "S"), ((bo, do), (bs, ds)), directions
    ):
        _, jvp = torch.func.jvp(lambda d: decode(decoder, bf, d), (df,), (direction,))
        _, jvp_ref = torch.func.jvp(lambda d: decode(decoder, ref_base, d), (ref_detail,), (ref_direction,))
        response = jvp[valid]
        effects.append(
            (
                scene,
                name,
                "JVP",
                0.0,
                source_rms,
                incoming_rms,
                float(rms(response)),
                projection(jvp, jvp_ref, valid),
            )
        )
        for fraction in fractions:
            dose = fraction * rms(df).item()
            detailed = fraction == fractions[0]
            yp, positive, plus_aux = tapped(decoder, bf, df + dose * direction, internals=detailed)
            yn, negative, minus_aux = tapped(decoder, bf, df - dose * direction, internals=detailed)
            stage = {}
            for key in positive:
                delta = ((positive[key] - negative[key]) / (2 * dose))[0, :, valid[0, 0]]
                per_channel = delta.square().mean(1).sqrt()
                stage[key] = float(rms(per_channel))
                if detailed:
                    channel_responses.extend(
                        (scene, name, fraction, key, channel, value)
                        for channel, value in enumerate(per_channel.tolist())
                    )
            for (block, kind, head, up), (_, _, _, down) in zip(plus_aux, minus_aux):
                signed = ((np.asarray(up) - np.asarray(down)) / (2 * dose)).tolist()
                aux.append((block, f"{name}_{kind}_finite_response", head, signed))
            del positive, negative
            ref = (
                decode(decoder, ref_base, ref_detail + dose * ref_direction)
                - decode(decoder, ref_base, ref_detail - dose * ref_direction)
            ) / (2 * dose)
            responses.append((name, fraction, stage))
            effects.append(
                (
                    scene,
                    name,
                    "finite",
                    fraction,
                    source_rms,
                    incoming_rms,
                    stage["image"],
                    projection((yp - yn) / (2 * dose), ref, valid),
                )
            )
    traces = []
    for (_, fraction, optical_response), (_, _, sar_response) in zip(
        responses[: len(fractions)], responses[len(fractions) :]
    ):
        for key, value in optical_response.items():
            sar_value = sar_response[key]
            ratio = value / sar_value if min(value, sar_value) > EPS else None
            previous = stage_reference.get(key)
            transfer = None
            if previous and ratio and min(optical_response[previous], sar_response[previous]) > EPS:
                transfer = ratio / (optical_response[previous] / sar_response[previous])
            traces.append((scene, fraction, key, value, sar_value, ratio, previous, transfer))
    return recon, moments, [(scene, *row) for row in aux], (effects, traces, channel_responses), "ok"


def paired_layer_summary(traces):
    groups = defaultdict(list)
    for _, fraction, stage, o, s, ratio, _, change in traces:
        groups[fraction, stage].append((o, s, ratio, change))
    for (fraction, stage), rows in groups.items():
        values = np.asarray(rows, dtype=float)
        matched = np.isfinite(values[:, :2]).all(axis=1)
        stat = paired_stats({"O": values[:, 0], "S": values[:, 1]}, matched, "S", "O")
        ratio = values[np.isfinite(values[:, 2]), 2]
        transfer = values[np.isfinite(values[:, 3]), 3]
        yield (
            fraction,
            stage,
            stat["count"],
            stat["delta"],
            *(stat["ci95"] or (None, None)),
            float(np.median(ratio)) if ratio.size else None,
            float(np.median(transfer)) if transfer.size else None,
        )
