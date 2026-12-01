"""Frozen CF1 scale, gray-statistic and component-gradient diagnostics."""

import argparse
import os
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
import torch
from torch.nn import functional as F

import run_rjrf_frozen as ft
from dcfd_losses import DCFDLoss
from e2_rjrf import reconstruction_terms, rms
from rjrf_evaluation import absolute_gates, archived_reference, evaluation_row, paired_stats
from run_cf1_ft_attribution import PARAMETERS, PROBE_SCALES, optical_probe, stats
from run_dcfd_frozen import device_identity, quantize, source_pair
from run_dpca_sourcewise import SOURCE_FIELDS
from run_dpca_val200 import CLIPPING, METRICS, clipping
from run_e2_aspr_pilot import summarize, write_csv
from run_e2_matched_no_pac import register_many
from run_qxs_reference_test1000 import MANIFEST, read_json, write_json
from run_rjrf_v2 import cuda_device
from train_direct_fusion import DirectFusionLosses, sha256_file
from utils.fusion_metrics import DEFAULT_PROFILE, FusionEvaluator


ROOT = Path("test_result/e2_ssca_v1")
OUTPUTS = {"scale": ROOT / "val200/offset200",
           "gray": Path("test_result/e2_cf1_gray_calibration_v1/val200/offset200"),
           "gradient": Path("test_result/e2_cf1_component_gradient_v1/val16/offset200")}
ALPHAS, RADII = (.1, .25, .5), (7, 15, 31)
IDENTITY = {f"I{i}": (0, dose) for i, dose in enumerate(ALPHAS, 1)}
SCALES = {f"S{i}": pair for i, pair in enumerate(((r, a) for r in RADII for a in ALPHAS), 1)}
SCALE_ARMS = {"B0": (0, 0.), **IDENTITY, **SCALES}
GRAY_ARMS = ("A0", "A1", "A2", "A3")
CACHE_SEED, RESAMPLES = 42, 2000
EPS = 1e-8
DIAGNOSTICS = (*CLIPPING, "correction_rms", "correction_mean", "gray_changed_fraction", "gray_mae_levels")
COMPONENTS = ("fusion", "intensity", "weighted_gradient", "optical")


def inputs(device):
    parent, config, splits = ft.inputs()
    pairs = splits["val"][200:400]
    if len(pairs) != 200:
        raise ValueError("Expected locked val200 offset 200")
    source_names = (*ft.SOURCES, "dcfd_losses.py", "run_cf1_ft_attribution.py", "run_rjrf_v2.py", Path(__file__).name)
    protocol = dict(dataset="QXS-SAROPT", split="val", offset=200, inference_precision="fp32",
                    metric_profile=DEFAULT_PROFILE, output_policy="clamp_then_uint8", device=device_identity(device),
                    split_manifest=MANIFEST.as_posix(), split_manifest_sha256=config["split_manifest_sha256"],
                    checkpoint=ft.PARENT.as_posix(), checkpoint_sha256=config["parent_checkpoint_sha256"],
                    gradient_weight=config["gradient_weight"], invalid_threshold=config["invalid_threshold"],
                    source_sha256={str(name): sha256_file(Path(name)) for name in source_names})
    return parent, pairs, protocol, config


def blur(image, radius):
    points = torch.arange(-radius, radius + 1, device=image.device, dtype=image.dtype)
    kernel = (-.5 * (points / (radius / 3)).square()).softmax(dim=0)
    x = F.conv2d(F.pad(image, (radius, radius, 0, 0), mode="reflect"), kernel.view(1, 1, 1, -1))
    return F.conv2d(F.pad(x, (0, 0, radius, radius), mode="reflect"), kernel.view(1, 1, -1, 1))


def float_cc(x, y):
    x, y = (item.double().flatten() for item in (x, y))
    x, y = x - x.mean(), y - y.mean()
    denom = float(x.norm() * y.norm())
    return float((x @ y) / denom) if denom > 0 else None


def gray_candidates(raw, optical):
    f, o = raw.double(), optical.double()
    mf, mo = f.mean(), o.mean()
    sf, so = f.std(unbiased=False), o.std(unbiased=False)
    if sf == 0 and so > 0:
        raise ValueError("Positive optical variance cannot be matched by a constant fusion image")
    a = so / sf if sf > 0 else f.new_ones(())
    return {"A0": (raw, 1.), "A1": (f - mf + mo, 1.),
            "A2": (a * (f - mf) + mf, float(a)), "A3": (a * (f - mf) + mo, float(a))}


def sar_zero_geometry(sar):
    zero = (sar == 0).astype(np.uint8)
    _, labels, values, _ = cv2.connectedComponentsWithStats(zero, connectivity=8)
    edge = np.unique(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1])))
    sizes = values[edge[edge != 0], cv2.CC_STAT_AREA]
    return (float(zero.mean()), float(sizes.sum() / zero.size), float(sizes.max(initial=0) / zero.size))


def image_row(terms, raw, baseline_u8, optical, sar, cached=None):
    metrics, source = cached[:2] if cached is not None else evaluation_row(terms._replace(raw=raw), {}, optical, sar)[:2]
    levels = quantize(raw).astype(np.int16) - baseline_u8.astype(np.int16)
    d = raw - terms.raw
    return metrics, source, (*clipping(raw), float(rms(d)), float(d.mean()), float((levels != 0).mean()),
                             float(np.abs(levels).mean()))


@torch.inference_mode()
def image_experiments(model, pairs, cache, stages, device):
    definitions = {"scale": SCALE_ARMS, "gray": GRAY_ARMS}
    rows = {stage: {arm: [] for arm in definitions[stage]} for stage in stages}
    geometry, gray_stats, parity = [], [], {}
    for i, pair in enumerate(pairs):
        scene = pair[0].stem
        _, sar, ycc, (o, s) = source_pair(pair, device)
        y = ycc[:, :, 0]
        original, _ = reconstruction_terms(model, o, s, model.encode_pair(o, s))
        raw = original.raw
        base_u8 = quantize(raw)
        reference = cache.get(scene)
        if i == 0:
            native = model(o, s)
            torch.testing.assert_close(raw, native, rtol=0, atol=0)
            parity = {"scene": scene, "native_max_error": float((raw - native).abs().max()),
                      "archived_scores_checked": bool(reference)}
            if reference is not None:
                fresh = evaluation_row(original, {}, y, sar)
                for name, actual, expected in zip(("official", "sourcewise"), fresh, reference):
                    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-10, equal_nan=True)
                    finite = np.isfinite(actual)
                    parity[name + "_archive_max_error"] = float(np.max(np.abs(np.asarray(actual)[finite] - np.asarray(expected)[finite])))
            else:
                reference = evaluation_row(original, {}, y, sar)
        if reference is None:
            reference = evaluation_row(original, {}, y, sar)
        baseline = image_row(original, raw, base_u8, y, sar, reference)
        if "scale" in rows:
            shift = original.source_base[:, :1] - original.base
            corrections = {0: shift, **{r: blur(shift, r) for r in RADII}}
            rows["scale"]["B0"].append(baseline)
            for arm, (radius, dose) in (*IDENTITY.items(), *SCALES.items()):
                rows["scale"][arm].append(image_row(original, raw + dose * corrections[radius], base_u8, y, sar))
            geometry.append((scene, *sar_zero_geometry(sar)))
        if "gray" in rows:
            cc0 = float_cc(raw, o)
            for arm, (candidate, gain) in gray_candidates(raw, o).items():
                row = baseline if arm == "A0" else image_row(original, candidate, base_u8, y, sar)
                rows["gray"][arm].append(row)
                cc = float_cc(candidate, o)
                cc_delta = cc - cc0 if cc is not None and cc0 is not None and gain > 0 else None
                if cc_delta is not None and abs(cc_delta) > 1e-10:
                    raise ArithmeticError(f"Unexpected floating CC change under positive affine calibration: {scene}/{arm}")
                q = quantize(candidate).astype(np.float64)
                cc_uint8 = row[1][SOURCE_FIELDS.index("CC_O")]
                gray_stats.append((scene, arm, gain, float(candidate.double().mean()), float(candidate.double().std(unbiased=False)),
                                   float(o.double().mean()), float(o.double().std(unbiased=False)), cc, cc_delta,
                                   float(q.mean()), float(q.std()), cc_uint8))
        if i == 0 or (i + 1) % 25 == 0 or i + 1 == len(pairs):
            print(f"CF1 image audits: {i + 1}/{len(pairs)}", flush=True)
    return rows, geometry, gray_stats, parity


def identity_envelope(x, y, target, select):
    """Best identity result at the requested x, with no extrapolation."""
    options = [b for a, b in zip(x, y) if abs(a - target) <= EPS]
    options.extend(y0 + (target - x0) / (x1 - x0) * (y1 - y0)
                   for x0, x1, y0, y1 in zip(x, x[1:], y, y[1:]) if min(x0, x1) < target < max(x0, x1))
    return select(options) if options else None


def matched_advantage(gain, mi, mode):
    # First column is B0, followed by the three same-direction identity doses and the candidate.
    cost = np.maximum(-mi, 0.)
    if mode == "same_gain":
        if gain[-1] <= 0:
            return None
        reference = identity_envelope(gain[:4], cost[:4], gain[-1], min)
        return reference - cost[-1] if reference is not None else None
    reference = identity_envelope(cost[:4], gain[:4], cost[-1], max)
    return gain[-1] - reference if reference is not None else None


def tradeoff(output, values, rows):
    gain, mi = values["CC_O"], values["MI_S"]
    mask = np.isfinite([*gain.values(), *mi.values()]).all(axis=0)
    ids = np.flatnonzero(mask)
    if not len(ids):
        raise ValueError("No common finite CC_O/MI_S pairs for scale tradeoff")
    arms = tuple(SCALE_ARMS)
    dg, dm = (np.stack([data[arm][mask] - data["B0"][mask] for arm in arms], axis=1) for data in (gain, mi))
    means_g, means_m = dg.mean(0), dm.mean(0)
    samples = np.random.default_rng(CACHE_SEED).integers(len(ids), size=(RESAMPLES, len(ids)))
    boot_g, boot_m = dg[samples].mean(1), dm[samples].mean(1)
    supplements = []
    for i, (arm, (radius, dose)) in enumerate(SCALE_ARMS.items()):
        g, m = means_g[i], means_m[i]
        summary = [arm, radius, dose, len(ids), g, m, m >= 0, g / max(-m, EPS) if m < 0 else None,
                   float(np.mean([row[2][len(CLIPPING)] for row in rows[arm]]))]
        for mode in ("same_gain", "same_cost"):
            selected = [0, 1, 2, 3, i]
            if arm in SCALES:
                estimate = matched_advantage(means_g[selected], means_m[selected], mode)
                boot = [matched_advantage(j, k, mode) for j, k in zip(boot_g[:, selected], boot_m[:, selected])]
                finite = [x for x in boot if x is not None]
                coverage = len(finite) / RESAMPLES
                ci = np.quantile(finite, [.025, .975]).tolist() if len(finite) >= 2 and estimate is not None else [None, None]
                summary.extend((estimate, *ci, coverage))
            else:
                summary.extend((None, None, None, None))
        supplements.append(summary)
    columns = ("arm", "radius", "alpha", "common_count", "delta_cc_o", "delta_mi_s", "no_sar_mi_loss", "efficiency",
               "correction_rms", "same_gain_mi_saved", "same_gain_ci_low", "same_gain_ci_high", "same_gain_support",
               "same_cost_cc_improvement", "same_cost_ci_low", "same_cost_ci_high", "same_cost_support")
    write_csv(output / "scale_tradeoff.csv", columns, supplements)
    return [item[0] for item in supplements if ((item[10] is not None and item[10] > 0 and item[12] >= .9)
                                               or (item[14] is not None and item[14] > 0 and item[16] >= .9))]


def image_summary(output, ids, rows, stage):
    baseline = next(iter(rows))
    for arm in rows:
        (output / arm).mkdir()
    contrasts = [(baseline, arm) for arm in rows if arm != baseline]
    summary = summarize(output, ids, rows, contrasts, diagnostic_fields=DIAGNOSTICS, source_metrics=SOURCE_FIELDS)
    fields = (*METRICS, *SOURCE_FIELDS)
    stacked = np.asarray([[(*row[0], *row[1]) for row in rows[arm]] for arm in rows])
    values = {key: dict(zip(rows, stacked[:, :, i])) for i, key in enumerate(fields)}
    masks = {key: np.isfinite(list(v.values())).all(axis=0) for key, v in values.items()}
    for filename, metrics in (("comparison_14_metrics.csv", METRICS), ("comparison_sourcewise.csv", SOURCE_FIELDS)):
        write_csv(output / filename, ("metric", "common_count", *rows), (
            (key, int(masks[key].sum()), *(float(v[masks[key]].mean()) if masks[key].any() else None
                                         for v in values[key].values())) for key in metrics))
    coverage = {}
    for name in ("MS_SSIM", "MS_SSIM_O", "MS_SSIM_S"):
        available = np.isfinite(values[name][baseline])
        if name == "MS_SSIM" and len(ids) == 200 and int(available.sum()) != 121:
            raise ValueError("CF1 MS-SSIM coverage differs from the locked 121-scene reference")
        coverage[name] = {arm: dict(finite_count=int(np.isfinite(v).sum()),
            lost_ids=[scene for scene, lost in zip(ids, available & ~np.isfinite(v)) if lost],
            gained_ids=[scene for scene, gained in zip(ids, ~available & np.isfinite(v)) if gained],
            fixed_cf1=paired_stats(values[name], available, baseline, arm)
                      if available.any() and np.isfinite(v[available]).all() else None)
            for arm, v in values[name].items()}
    candidates = {}
    for _, arm in contrasts:
        scores = {key: paired_stats(v, masks[key], baseline, arm) for key, v in values.items()}
        ms = coverage["MS_SSIM"][arm]["fixed_cf1"]
        scores["MS_SSIM"] = ms or dict(delta=None, relative_pct=None, count=0, ci95=None)
        candidates[arm] = dict(**absolute_gates({key: item["delta"] for key, item in scores.items()},
                               {key: item["relative_pct"] for key, item in scores.items()}, ms is not None), scores=scores)
    evidence = tradeoff(output, values, rows) if stage == "scale" else []
    write_json(output / "coverage.json", coverage)
    passed = [arm for arm, score in candidates.items() if score["passed"]]
    decision = "passes_comprehensive_gate" if passed else "identity_advantage_below_gate" if evidence else "below_gate"
    write_json(output / "screening.json", dict(passed=passed, decision=decision,
                                               identity_advantage_candidates=evidence, candidates=candidates))
    for filename, selected in (("correction_energy.csv", DIAGNOSTICS[len(CLIPPING):]),
                               ("clipping_statistics.csv", CLIPPING)):
        indices = [DIAGNOSTICS.index(name) for name in selected]
        write_csv(output / filename, ("arm", "image", *selected), (
            (arm, scene, *(row[2][j] for j in indices)) for arm, data in rows.items() for scene, row in zip(ids, data)))
    return summary


GRAD_FIELDS = ("group", "direction", "norm", "optical_norm", "dot_with_optical", "cos_with_optical")
MOVE_FIELDS = ("dose", "direction", "target_norm", "actual_parameter_norm", "optical_delta_first_order",
               "fusion_loss_delta", "intensity_loss_delta", "weighted_gradient_loss_delta", "optical_probe_delta",
               "optical_ssim_delta", "optical_ms_ssim_delta", "raw_image_delta_rms")


def component_probe(model, pair, protocol, device):
    _, _, ycc, (o, s) = source_pair(pair, device)
    valid = (s > protocol["invalid_threshold"] / 255).float()
    direct, opt = DirectFusionLosses().to(device), DCFDLoss().to(device)
    weight = protocol["gradient_weight"]
    rates_by_group = protocol["parameter_learning_rates"]
    params = {name: p for name, p in model.named_parameters() if p.requires_grad}
    group_by_param = protocol.get("parameter_groups")
    group_by_param = ({name: name.split(".", 1)[0] for name in params}
                      if group_by_param is None else group_by_param)
    with torch.enable_grad():
        raw = model(o, s)
        total, intensity, gradient = direct.fusion(o, s, raw, valid, weight)
        optical = optical_probe(opt, raw.clamp(0, 1), o)
        objectives = (total, intensity, weight * gradient, optical)
        tapes = {key: torch.autograd.grad(loss, tuple(params.values()), retain_graph=key != "optical")
                 for key, loss in zip(COMPONENTS, objectives)}
    flat = {key: torch.cat([g.detach().reshape(-1) for g in tape]).double() for key, tape in tapes.items()}
    if not all(g.isfinite().all() for g in flat.values()):
        raise FloatingPointError(f"Non-finite component gradient: {pair[0].stem}")
    err = float((flat["fusion"] - flat["intensity"] - flat["weighted_gradient"]).norm())
    scale = max(float(flat[key].norm()) for key in COMPONENTS[:3])
    if err > 1e-6 + 1e-4 * scale:
        raise ArithmeticError(f"Fusion gradient fails component closure: {pair[0].stem}, residual {err}")
    grad_rows, closure = [], []
    for group in ("all", *rates_by_group):
        positions = [i for i, name in enumerate(params) if group == "all" or group_by_param[name] == group]
        vectors = {key: torch.cat([tape[i].detach().reshape(-1) for i in positions]).double() for key, tape in tapes.items()}
        go = vectors["optical"]
        no = float(go.norm())
        dots = {}
        for key, vector in vectors.items():
            norm, dot = float(vector.norm()), float(vector @ go)
            dots[key] = dot
            grad_rows.append((group, key, norm, no, dot, max(-1., min(1., dot / (norm * no))) if norm * no else None))
        closure.append((group, dots["fusion"], dots["intensity"] + dots["weighted_gradient"],
                        dots["fusion"] - dots["intensity"] - dots["weighted_gradient"], err if group == "all" else None))
    rates = [rates_by_group[group_by_param[name]] for name in params]
    movements = {key: torch.cat([(-rate * g).flatten() for rate, g in zip(rates, tape)]).double()
                 for key, tape in tapes.items()}
    fusion_norm = float(movements["fusion"].norm())
    size = [p.numel() for p in params.values()]
    move_rows = []
    with torch.no_grad():
        y, before = ycc[:, :, 0], quantize(raw)
        ss0, ms0 = FusionEvaluator._ssim_pair(y, before), FusionEvaluator._ms_ssim_pair(y, before)
        for dose, key, vector in ((a, key, vec) for a in (.25, 1.) for key, vec in movements.items()):
            target, own = fusion_norm * dose, float(vector.norm())
            if not own:
                move_rows.append((dose, key, target, *([None] * 9)))
                continue
            changed = tuple((p + d.reshape_as(p).to(p.dtype)) for p, d in zip(params.values(), (target / own * vector).split(size)))
            actual = torch.cat([(new - old).flatten() for new, old in zip(changed, params.values())]).double()
            after = torch.func.functional_call(model, dict(zip(params, changed)), (o, s))
            if not after.isfinite().all():
                raise FloatingPointError(f"Non-finite component virtual step: {pair[0].stem}/{key}")
            lf, li, lg = direct.fusion(o, s, after, valid, weight)
            lo = optical_probe(opt, after.clamp(0, 1), o)
            q = quantize(after)
            ss, ms = FusionEvaluator._ssim_pair(y, q), FusionEvaluator._ms_ssim_pair(y, q)
            move_rows.append((dose, key, target, float(actual.norm()), float(actual @ flat["optical"]),
                float(lf - total), float(li - intensity), float(weight * (lg - gradient)), float(lo - optical),
                ss - ss0, ms - ms0 if np.isfinite(ms) and np.isfinite(ms0) else None, float(rms(after - raw))))
    return grad_rows, closure, move_rows


def export_grad(output, model, pairs, protocol, device, label="CF1-E04"):
    grad, closure, moved = [], [], []
    frozen = ft.snapshot(model)
    for pair in pairs:
        scene = pair[0].stem
        a, b, c = component_probe(model, pair, protocol, device)
        for dst, src in ((grad, a), (closure, b), (moved, c)):
            dst.extend((scene, *row) for row in src)
        print(f"{label} component probe: {scene}", flush=True)
    ft.require_unchanged(frozen, model)
    target = output / label
    target.mkdir()
    write_csv(target / "gradients.csv", ("image", *GRAD_FIELDS), grad)
    write_csv(target / "dot_closure.csv", ("image", "group", "fusion_dot", "sum_component_dot", "dot_residual", "gradient_residual_l2"), closure)
    write_csv(target / "virtual_steps.csv", ("image", *MOVE_FIELDS), moved)
    groups = {group: {key: {name: stats(row[i] for row in grad if row[1:3] == (group, key))
                          for i, name in enumerate(GRAD_FIELDS[2:], 3)} for key in COMPONENTS}
              for group in ("all", *protocol["parameter_learning_rates"])}
    moves = {str(dose): {key: {name: stats(row[i] for row in moved if row[1:3] == (dose, key))
                         for i, name in enumerate(MOVE_FIELDS[2:], 3)} for key in COMPONENTS} for dose in (.25, 1.)}
    all_dots = {key: np.asarray([row[5] for row in grad if row[1:3] == ("all", key)])
                for key in ("intensity", "weighted_gradient")}
    conflict = [key for key in all_dots if (interval := groups["all"][key]["dot_with_optical"]["ci95"])
                and interval[1] < 0]
    write_json(target / "summary.json", dict(gradients=groups, virtual_steps=moves,
        components_with_negative_dot_ci95=conflict,
        weighted_gradient_minus_intensity_dot=stats(all_dots["weighted_gradient"] - all_dots["intensity"]),
        max_absolute_dot_residual=max(abs(row[4]) for row in closure)))
    return {label: {key + "_dot_optical": groups["all"][key]["dot_with_optical"]["mean"] for key in COMPONENTS}}


def register(output, protocol, stage):
    source = output / "registry_metrics.json"
    summaries = read_json(source)
    group = f"QXS-CF1-{stage.upper()}-AUDIT-V1-OFFSET200"
    register_many([dict(id=f"{group}-{arm}", comparable_group=group, dataset="QXS-SAROPT", split="val", offset=200,
        sample_count=len(protocol["scene_ids"]), task="fusion_diagnostic" if stage == "gradient" else "fusion",
        method=arm, status="development_validation", result_dir=(output / arm).as_posix(),
        metadata_path=(output / "run_metadata.json").as_posix(), checkpoint=protocol["checkpoint"],
        checkpoint_sha256=protocol["checkpoint_sha256"], split_manifest=MANIFEST.as_posix(),
        split_manifest_sha256=protocol["split_manifest_sha256"], metric_profile=protocol["metric_profile"],
        output_policy=protocol["output_policy"], metrics=metrics, metric_source=dict(type="json_paths", path=source.as_posix(),
            paths={key: [arm, key] for key in metrics})) for arm, metrics in summaries.items()])


def protocol_for(stage, base, pairs, evidence=None):
    protocol = dict(base, scene_ids=[pair[0].stem for pair in pairs], stage=stage)
    if stage == "gradient":
        protocol.update(metric_profile="cf1_component_gradient_probe_v1", parameter_learning_rates=PARAMETERS,
                        optical_probe_scales=list(PROBE_SCALES), virtual_step_doses=[.25, 1.])
    else:
        protocol["baseline_archive"] = evidence
        if stage == "scale":
            protocol.update(arms={key: list(value) for key, value in SCALE_ARMS.items()},
                            gaussian="separable_reflect_sigma_radius_over_3", transfer="G1(O)-B0", sar_mask=None)
        else:
            protocol["arms"] = list(GRAY_ARMS)
    return protocol


def publish(stage, protocol, export):
    output = OUTPUTS[stage]
    work = output.with_name(f".{output.name}-pending-{uuid4().hex}")
    work.mkdir(parents=True)
    write_json(work / "registry_metrics.json", export(work))
    write_json(work / "run_metadata.json", protocol)
    work.rename(output)
    register(output, protocol, stage)
    print(f"CF1 {stage} audit: {output}", flush=True)


def run(stage, device, smoke):
    parent, pairs, base, config = inputs(device)
    model = ft.make_model(ft.CONTROL, parent).to(device)
    if stage == "gradient":
        pairs = pairs[:16]
        protocol = protocol_for(stage, base, pairs)
        if smoke:
            grad, closure, moves = component_probe(model, pairs[0], protocol, device)
            print(f"Gradient smoke: {pairs[0][0].stem}, all groups={grad[:4]}, closure={closure[0]}, virtual steps={len(moves)}")
        elif OUTPUTS[stage].exists():
            if read_json(OUTPUTS[stage] / "run_metadata.json") != protocol:
                raise FileExistsError(OUTPUTS[stage])
            register(OUTPUTS[stage], protocol, stage)
        else:
            publish(stage, protocol, lambda work: export_grad(work, model, pairs, protocol, device))
        return
    cache, evidence = archived_reference([pair[0].stem for pair in pairs], config)
    stages = ("scale", "gray") if stage == "images" else (stage,)
    protocols = {key: protocol_for(key, base, pairs, evidence) for key in stages}
    pending = []
    for key in stages:
        if not smoke and OUTPUTS[key].exists():
            if read_json(OUTPUTS[key] / "run_metadata.json") != protocols[key]:
                raise FileExistsError(OUTPUTS[key])
            register(OUTPUTS[key], protocols[key], key)
        else:
            pending.append(key)
    if not pending:
        return
    images, geometry, affine, parity = image_experiments(model, pairs[:1] if smoke else pairs, cache, pending, device)
    if smoke:
        print(f"Image smoke: {parity}, arms={ {key: len(value) for key, value in images.items()} }")
        return
    ids = [pair[0].stem for pair in pairs]
    for key in pending:
        def export(work):
            write_json(work / "baseline_parity.json", parity)
            if key == "scale":
                write_csv(work / "sar_zero_geometry.csv", ("image", "zero_fraction", "boundary_connected_zero_fraction",
                    "largest_boundary_zero_fraction"), geometry)
                write_json(work / "sar_mask_status.json", dict(verified_external_validity_mask=False,
                    zero_values_used_as_mask=False, scene_count=len(geometry),
                    mean_zero_fraction=float(np.mean([row[1] for row in geometry])),
                    mean_boundary_connected_zero_fraction=float(np.mean([row[2] for row in geometry]))))
            else:
                write_csv(work / "gray_statistics.csv", ("image", "arm", "scale", "float_mean", "float_std", "optical_mean",
                    "optical_std", "float_cc_o", "float_cc_o_delta", "uint8_mean", "uint8_std", "uint8_cc_o"), affine)
            return image_summary(work, ids, images[key], key)
        publish(key, protocols[key], export)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("images", "scale", "gray", "gradient"))
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    os.chdir(Path(__file__).resolve().parent)
    run(args.stage, cuda_device(), args.smoke)


if __name__ == "__main__":
    main()
