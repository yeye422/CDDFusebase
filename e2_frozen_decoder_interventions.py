"""Group-locked Decoder branch scaling on the frozen Optical Base E2 model."""

from contextlib import contextmanager

import torch

from diagnose_fcsr_decoder import gradients, signed_transfer, source_specific_mask
from e2_frozen_decoder_response import decode
from e2_frozen_mechanism_inputs import inputs
from run_dcfd_frozen import quantize
from run_e2_iccr_screen import score

BASELINE = "Original_alpha1"
SITES = {
    "B1_GDFN": ((0, "ffn"),),
    "B3_MDTA": ((2, "attn"),),
    "B4_MDTA": ((3, "attn"),),
    "B1_GDFN_B3_MDTA": ((0, "ffn"), (2, "attn")),
}
ALPHAS = (0.0, 0.25, 0.50, 0.75, 1.0)
ARMS = {
    f"{name}_alpha{round(alpha*100):03d}": (sites, alpha)
    for name, sites in SITES.items()
    for alpha in ALPHAS[:-1]
}
EDGE_FIELDS = ("EdgeTransfer_O", "EdgeTransfer_S")


@contextmanager
def residual_scale(decoder, sites, alpha):
    hooks = []
    try:
        for index, branch in sites:
            module = getattr(decoder.encoder_level2[index], branch)
            hooks.append(
                module.register_forward_hook(lambda _module, _args, branch_output: alpha * branch_output)
            )
        yield
    finally:
        for handle in hooks:
            handle.remove()


@torch.inference_mode()
def evaluate_scene(pair, model, device, *, smoke=False):
    optical, sar, valid, opt8, sar8 = inputs(pair, device)
    encoded, lw = model.encode_pair(optical, sar, return_diagnostics=True)
    base, detail = model.fuse_features(*encoded)
    decoder = model.decoder
    original = decode(decoder, base, detail)
    if smoke:
        torch.testing.assert_close(original, model(optical, sar), rtol=0.0, atol=1e-6)
        for which in SITES.values():
            with residual_scale(decoder, which, 1.0):
                torch.testing.assert_close(decode(decoder, base, detail), original, rtol=0.0, atol=0.0)
    gradients_o, gradients_s = gradients(optical), gradients(sar)
    mask_o = source_specific_mask(gradients_o, gradients_s, valid)
    mask_s = source_specific_mask(gradients_s, gradients_o, valid)

    def metric_row(image):
        regular, split, _ = score(quantize(image), opt8, sar8)
        measured = gradients(image)
        return (
            regular,
            (
                *split,
                signed_transfer(gradients_o, measured, mask_o),
                signed_transfer(gradients_s, measured, mask_s),
            ),
            (),
        )

    results = {}
    for arm, (sites, alpha) in ARMS.items():
        with residual_scale(decoder, sites, alpha):
            results[arm] = metric_row(decode(decoder, base, detail))
    if smoke:
        torch.testing.assert_close(decode(decoder, base, detail), original, rtol=0.0, atol=0.0)
        results[BASELINE] = metric_row(original)
    stats = {
        key + "_rms": float(x.float().square().mean().sqrt())
        for key, x in zip(
            ("optical_base", "optical_detail", "sar_base", "sar_detail", "fused_base", "fused_detail"),
            (*encoded, base, detail),
        )
    }
    stats.update(candidate_edge_pixels_O=int(mask_o.sum()), candidate_edge_pixels_S=int(mask_s.sum()))
    for source in ("optical", "sar"):
        gates = lw[f"{source}_gates"].float()
        stats[f"{source}_gate_mean"] = float(gates.mean())
        for i, values in enumerate(gates.unbind(2), 1):
            stats[f"{source}_gate_{i}_mean"] = float(values.mean())
    return results, stats
