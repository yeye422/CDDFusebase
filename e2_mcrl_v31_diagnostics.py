"""V3.1 conditional projection diagnostics and fixed output-gradient probe."""

from pathlib import Path

import numpy as np
import torch

import e2_mcrl_v2_evaluation as common
from e2_mcrl_v2_loss import MARGIN_RHO, SCALES, SIDES, region_statistics
from e2_mcrl_v31_loss import B_MIN, EPS, VAR_THRESHOLD, MCRLV31Loss, domain_amplitude
from run_e2_aspr_pilot import summarize, write_csv
from run_e2_drpr_pilot import register_many_safely
from run_qxs_reference_test1000 import read_json, write_json
from train_direct_fusion import DirectFusionLosses, sha256_file

OUTPUT = Path("test_result/e2_mcrl_v31")
GROUP = "QXS-E2-MCRL-V31-SEED42"
BASE = "P0-Base"
H, HD = "V2-H", "V2-HD"
PROBES = ("P0-Amp", "P0-Rad", "P0-AR")
BUDGET = .025
WEAK = {"CC": .010, "MS_SSIM": .005, "SSIM": .0025, "PSNR": .150}
FLOORS = dict(MI=4.45, FMI=.7090, VIF=.3958, Qabf=.8083, SCD=1.45)
P0_NABF_LIMIT = .03866


def diagnostic_rows(loss, fused, optical, sar, valid):
    native = tuple(x.flatten(1).unsqueeze(1) for x in (fused, optical, sar, valid))
    for scale, region in zip(("native", *SCALES), (native, *loss.domains(fused, optical, sar, valid))):
        relation = region_statistics(*region, direct_grad=False)
        conditional, eligible = domain_amplitude(region)
        matrices = {k: relation[k][0].cpu().numpy() for k in ("count", "complement", "direct", "source_corr")}
        eligible = eligible[0].cpu().numpy()
        for i, name in enumerate(SIDES):
            side = {key: value[0].cpu().numpy() for key, value in conditional[i].items()}
            var_source, cov = (relation["residuals"][i][j][0].cpu().numpy() for j in (1, 2))
            for block in np.flatnonzero(eligible):
                source_corr = float(matrices["source_corr"][block])
                variance = float(side["variance"][block])
                ols = bool(side["ols"][block])
                if not ols:
                    stratum = "low_other_variance"
                elif source_corr < -.2:
                    stratum = "negative"
                elif source_corr > .2:
                    stratum = "positive"
                else:
                    stratum = "weak"
                yield dict(scale=scale, block=int(block), side=name, pixels=int(matrices["count"][block]),
                    beta=float(cov[block] / (var_source[block] + EPS)),
                    conditional_gain=float(side["covariance"][block] / variance) if variance > EPS else None,
                    residual_variance=variance, energy_ratio=float(variance / (var_source[block] + EPS)),
                    ols=ols, stratum=stratum, rho_os=source_corr, direct=float(matrices["direct"][block, i]),
                    complement=float(matrices["complement"][block, i]), amplitude_active=bool(side["active"][block]))


def diagnostic_summary(rows):
    subsets = {}
    for row in rows:
        key = (row["model"], row["scale"], row["side"], row["scene_id"])
        strata = ("standard_ols", row["stratum"]) if row["ols"] else (row["stratum"],)
        for stratum in strata:
            subsets.setdefault((*key, stratum), []).append(row)
    grouped = {}
    for (model, scale, side, scene, stratum), block_rows in subsets.items():
        structural = [r for r in block_rows if r["residual_variance"] > VAR_THRESHOLD]
        low = [r for r in structural if r["conditional_gain"] < B_MIN]
        correlated = [r for r in structural if r["complement"] >= MARGIN_RHO]
        low_direct = common.mean(r["direct"] for r in low)
        other_direct = common.mean(r["direct"] for r in structural if r["conditional_gain"] >= B_MIN)
        grouped.setdefault((model, scale, side, stratum), []).append(dict(
            scene_id=scene, low_fraction=len(low) / len(structural) if structural else None,
            low_fraction_correlated=(sum(r["conditional_gain"] < B_MIN for r in correlated) / len(correlated)
                                     if correlated else None),
            direct_low=low_direct, direct_other=other_direct,
            direct_gap=other_direct - low_direct if low_direct is not None and other_direct is not None else None,
            amplitude_activation=common.mean(r["amplitude_active"] for r in block_rows),
            conditional_gain=common.mean(r["conditional_gain"] for r in structural),
            residual_variance=common.mean(r["residual_variance"] for r in block_rows),
            energy_ratio=common.mean(r["energy_ratio"] for r in block_rows), structure_blocks=len(structural),
            low_gain_blocks=len(low),
            eligible_blocks=len(block_rows)))
    result = []
    for (model, scale, side, stratum), scene_rows in grouped.items():
        gaps = np.asarray([r["direct_gap"] for r in scene_rows if r["direct_gap"] is not None])
        estimates = {key: common.mean(row[key] for row in scene_rows) for key in scene_rows[0] if key != "scene_id"}
        structure_blocks = sum(row["structure_blocks"] for row in scene_rows)
        low_blocks = sum(row["low_gain_blocks"] for row in scene_rows)
        result.append(dict(model=model, scale=scale, side=side, stratum=stratum, scenes=len(scene_rows),
                           direct_gap_scenes=len(gaps), direct_gap_ci95=common.reference.confidence_interval(gaps),
                           pooled_low_fraction=low_blocks / structure_blocks if structure_blocks else None,
                           **estimates))
    return result


def write_diagnostics(work, rows):
    columns = ("model", "scene_id", "scale", "block", "side", "pixels")
    for name, fields in (("conditional_projection.csv", ("conditional_gain", "residual_variance", "energy_ratio", "ols")),
                         ("joint_projection_statistics.csv", ("beta", "conditional_gain", "residual_variance", "energy_ratio",
                                                              "complement", "direct", "rho_os", "stratum", "ols", "amplitude_active")),
                         ("amplitude_activation.csv", ("amplitude_active", "residual_variance", "ols"))):
        write_csv(work / name, (*columns, *fields), ([r[k] for k in (*columns, *fields)] for r in rows))
    stats = diagnostic_summary(rows)
    if stats:
        write_csv(work / "source_correlation_strata.csv", tuple(stats[0]), (row.values() for row in stats))
    write_json(work / "summary.json", dict(strata=stats))


def rms(delta, valid):
    safe = torch.where(valid, delta, 0.)
    return (safe.square().sum() / valid.sum().clamp_min(1)).sqrt()


def normalized(direction, valid):
    direction = torch.where(valid, direction, 0.)
    norm = rms(direction, valid)
    if not bool(torch.isfinite(norm)):
        raise FloatingPointError("Non-finite probe direction")
    return direction / (norm + 1e-12) if float(norm) > 1e-10 else torch.zeros_like(direction)


def perturb(fused, direction, valid):
    direction = normalized(direction, valid)
    if not bool(direction.any()):
        return fused, 0., 0.
    proposed = fused + BUDGET * direction
    clamped = torch.where(valid, proposed.clamp(0., 1.), fused)
    clipped = float((((proposed < 0) | (proposed > 1)) & valid).sum() / valid.sum().clamp_min(1))
    if float(rms(clamped - fused, valid)) > BUDGET + 1e-7:
        # Existing out-of-range values can make clipping spend extra budget.
        nearest = torch.where(valid, fused.clamp(0., 1.), fused)
        if float(rms(nearest - fused, valid)) > BUDGET:
            raise ValueError("A box-constrained probe is infeasible within the locked RMS budget")
        lo, hi = 0., 1.
        for _ in range(24):
            mid = (lo + hi) * .5
            if float(rms(torch.lerp(nearest, clamped, mid) - fused, valid)) <= BUDGET:
                lo = mid
            else:
                hi = mid
        clamped = torch.lerp(nearest, clamped, lo)
    return clamped, float(rms(clamped - fused, valid)), clipped


def probe_scene(loss, original, fused, optical, sar, valid):
    with torch.inference_mode(False), torch.enable_grad():
        f = fused.detach().float().clone().requires_grad_(True)
        o, s, m = (x.detach().clone() for x in (optical, sar, valid))
        amplitude, _ = loss.amplitude(f, o, s, m)
        _, intensity, _ = original.fusion(o, s, f, m, 10.)
        coord = loss.coordination(f, o, s, m)["L_I_coord"]
        g_a, = torch.autograd.grad(amplitude["L_A"], f, retain_graph=True)
        g_o, = torch.autograd.grad(amplitude["L_A_O"], f)
        g_i, = torch.autograd.grad(intensity, f)
        g_c, = torch.autograd.grad(coord, f)
        if not all(bool(g.isfinite().all()) for g in (g_a, g_o, g_i, g_c)):
            raise FloatingPointError("Non-finite output gradient in P0")
        a, r = -g_a, -(g_c - g_i)
        joint = .5 * (normalized(a, m) + normalized(r, m))
        directions = tuple(perturb(f.detach(), d, m) for d in (a, r, joint))
        norm_i, norm_c = (float(g.norm()) for g in (g_i, g_c))
        cosine = float((g_i * g_c).sum()) / (norm_i * norm_c) if norm_i and norm_c else None
        stats = (norm_i, norm_c, cosine, float(g_a.norm()), float(g_o.norm()), float(r.norm()), float(joint.norm()))
        return directions, stats


def finite_pair(values, left, right, fixed=None):
    valid = np.isfinite(values[left]) & np.isfinite(values[right])
    if fixed is not None:
        valid &= fixed
    return common.paired_stats(values, valid, left, right)


def probe_selection(effects, amplitude_supported, ar_vs_amp):
    amp = effects["P0-Amp"]["fidelity"] and bool({"CC", "MS_SSIM"} & set(effects["P0-Amp"]["gains"]))
    rad = effects["P0-Rad"]["fidelity"] and bool({"PSNR", "SSIM"} & set(effects["P0-Rad"]["gains"]))
    joint = effects["P0-AR"]
    if amplitude_supported and amp:
        return ["V3.1-A", "V3.1-AR"] if joint["fidelity"] and joint["gains"] and ar_vs_amp else ["V3.1-A"]
    if rad and not amplitude_supported:
        return ["V3.1-R"]
    if joint["fidelity"] and len(joint["gains"]) >= 2:
        return ["V3.1-AR"]
    return []


def screen_probe(work, ids, results, gradients, diagnosis):
    v2 = common.previous
    values = {key: {arm: np.array([(*a, *b)[j] for a, b, _ in rows], dtype=float)
                    for arm, rows in results.items()} for j, key in enumerate(v2.FIELDS)}
    scenarios = [r for r in diagnosis["strata"] if (r["model"], r["scale"], r["side"], r["stratum"]) ==
                 (H, "regional", "O", "standard_ols")]
    region = scenarios[0] if scenarios else {}
    mechanism_checks = dict(low_gain=common.at_least(region.get("pooled_low_fraction"), .20),
                            direct_gap=bool(region.get("direct_gap_ci95") and region["direct_gap_ci95"][0] > 0),
                            optical_gradient=any(row[4] > 0 for row in gradients))
    effects, paired = {}, []
    for arm in PROBES:
        result = {}
        for key, vectors in values.items():
            stats = finite_pair(vectors, BASE, arm)
            result[key] = stats
            paired.append((BASE, arm, key, stats["count"], stats["baseline"], stats["candidate"], stats["delta"],
                           *(stats["ci95"] or (None, None))))
        fixed = np.isfinite(values["MS_SSIM"][BASE])
        lost = np.asarray(ids)[fixed & ~np.isfinite(values["MS_SSIM"][arm])].tolist()
        metric_checks = {k: common.at_least(result[k]["candidate"], threshold) for k, threshold in FLOORS.items()}
        metric_checks.update(Nabf=common.at_most(result["Nabf"]["candidate"], P0_NABF_LIMIT)
                             and common.at_most(result["Nabf"]["delta"], .010),
                             ms_ssim_coverage=bool(fixed.any() and not lost))
        gains = [k for k, threshold in WEAK.items() if common.at_least(result[k]["delta"], threshold)]
        effects[arm] = dict(fidelity=all(metric_checks.values()), gates=metric_checks, gains=gains,
                            ms_new_nonfinite=lost, comparisons=result)
    additional = []
    for key in WEAK:
        stats = finite_pair(values[key], "P0-Amp", "P0-AR", np.isfinite(values[key][BASE]))
        if stats["ci95"] and stats["ci95"][0] > 0:
            additional.append(key)
    selected = probe_selection(effects, all(mechanism_checks.values()), additional)
    write_csv(work / "paired_comparison.csv", ("control", "candidate", "metric", "common_count", "control_mean",
              "candidate_mean", "candidate_minus_control", "ci95_low", "ci95_high"), paired)
    write_json(work / "screening.json", dict(selected_arms=selected, mechanism_checks=mechanism_checks,
             ar_additional_over_amp=additional, effects=effects, weak_targets=WEAK, fidelity_floors=FLOORS,
             nabf_limit=P0_NABF_LIMIT, rms_budget=BUDGET))
    return selected


def register_probe(root, protocol):
    source = root / "registry_metrics.json"
    group = f"{GROUP}-P0-PROBE"
    record = protocol["checkpoints"][H]
    register_many_safely([dict(id=f"{group}-{arm}", comparable_group=group, dataset="QXS-SAROPT", method=arm,
        split="val", offset=0, sample_count=len(protocol["scene_ids"]), task="fusion",
        status="diagnostic_fixed_subset", result_dir=(root / arm).as_posix(),
        metadata_path=(root / "run_metadata.json").as_posix(), raw_metrics=(root / arm / "metrics.csv").as_posix(),
        split_manifest=protocol["split_manifest"], split_manifest_sha256=protocol["split_manifest_sha256"],
        **record, metric_profile=protocol["metric_profile"], output_policy=protocol["output_policy"], metrics=metrics,
        metric_source=dict(type="json_paths", path=source.as_posix(), paths={key: [arm, key] for key in metrics}))
        for arm, metrics in read_json(source).items()])


def p0(config, paths, device, *, diagnostics, probe):
    ids, pairs, manifest = common.data("val200")
    diag_root, probe_root = OUTPUT / "p0_diagnostics", OUTPUT / "p0_probe"
    diag_paths = {k: paths[k] for k in (common.reference.E2, common.FT_R1, common.V1_R1, common.V1_R2, H, HD)}
    diag_protocol = common.protocol_for("v31-diagnose", config, diag_paths, ids, manifest, device)
    runner = sha256_file(Path(__file__))
    loss_hash = sha256_file(Path("e2_mcrl_v31_loss.py"))
    diag_protocol.update(v31_diagnostics_sha256=runner, v31_loss_sha256=loss_hash)
    diag_ready = common.revision_checked(diag_root, diag_protocol) if diag_root.exists() else False
    if probe and not (diag_ready or diagnostics):
        raise ValueError("Run diagnose first or use p0 to combine diagnosis and probing")
    probe_protocol = common.protocol_for("v31-probe", config, {H: paths[H]}, ids, manifest, device,
                    diagnostic_protocol_sha256=common.v1.digest(diag_protocol), budget=BUDGET,
                    v31_diagnostics_sha256=runner, v31_loss_sha256=loss_hash)
    if diag_ready:
        probe_protocol["diagnostic_summary_sha256"] = sha256_file(diag_root / "summary.json")
    probe_ready = common.revision_checked(probe_root, probe_protocol) if probe and diag_ready else False
    need_diag, need_probe = diagnostics and not diag_ready, probe and not probe_ready
    if not (need_diag or need_probe):
        if probe:
            register_probe(probe_root, probe_protocol)
        print(read_json(probe_root / "screening.json")["selected_arms"] if probe else diag_root, flush=True)
        return
    loss, original = MCRLV31Loss().to(device), DirectFusionLosses().to(device)
    region_rows, probe_rows, gradient_rows, perturbation = [], [], [], []
    current = diag_paths if need_diag else {H: paths[H]}
    threshold = config["dataset_config"]["invalid_threshold"]
    for arm, scene, o_gray, sar, fused, o, s, valid in common.predictions(current, pairs, device, threshold):
        if need_diag:
            region_rows.extend(dict(model=arm, scene_id=scene, **row)
                               for row in diagnostic_rows(loss, fused, o, s, valid))
        if need_probe and arm == H:
            directions, stats = probe_scene(loss, original, fused, o, s, valid)
            gradient_rows.append((scene, *stats))
            for label, (image, actual, clipped) in zip((BASE, *PROBES), ((fused, 0., 0.), *directions)):
                if actual > BUDGET + 1e-7:
                    raise ValueError(f"Probe exceeded RMS budget: {scene} {label}")
                score = common.reference.score(common.quantize(image), o_gray, sar)
                probe_rows.append((label, scene, score))
                perturbation.append((label, scene, actual, clipped))
                region_rows.extend(dict(model=label, scene_id=scene, **row)
                                   for row in diagnostic_rows(loss, image, o, s, valid))
    if need_diag:
        work = common.v1.pending(diag_root)
        write_diagnostics(work, [r for r in region_rows if r["model"] in diag_paths])
        common.publish(work, diag_root, diag_protocol)
    if need_probe:
        probe_protocol["diagnostic_summary_sha256"] = sha256_file(diag_root / "summary.json")
        work = common.v1.pending(probe_root)
        results = {arm: [row for key, _, row in probe_rows if key == arm] for arm in (BASE, *PROBES)}
        for arm in results:
            (work / arm).mkdir()
        summaries = summarize(work, ids, results, (), diagnostic_fields=(), source_metrics=common.v1.matched.PAIR_FIELDS)
        for name, fields, col in (("metrics.csv", common.reference.METRICS, 0),
                                  ("sourcewise.csv", common.v1.matched.PAIR_FIELDS, 1)):
            common.previous.write_panel(work / name, ids, fields,
                                        {key: [row[col] for row in group] for key, group in results.items()})
        write_csv(work / "actual_perturbation_rms.csv", ("method", "scene_id", "actual_rms", "clipped_fraction"), perturbation)
        write_csv(work / "gradient_directions.csv", ("scene_id", "norm_I", "norm_C", "cos_I_C", "norm_A", "norm_A_O",
                                                      "norm_R", "norm_AR"), gradient_rows)
        write_diagnostics(work, [r for r in region_rows if r["model"] in results])
        write_json(work / "registry_metrics.json", summaries)
        decision = screen_probe(work, ids, results, [r[1:] for r in gradient_rows], read_json(diag_root / "summary.json"))
        common.publish(work, probe_root, probe_protocol)
        register_probe(probe_root, probe_protocol)
        print(f"P0 selected arms: {decision}", flush=True)
