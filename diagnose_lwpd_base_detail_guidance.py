"""Frozen val64 tests of Base guidance and Base-defined Detail contribution."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from diagnose_cddfuse_lwpd_features import DIRECTIONS, MODALITIES, edge_regions, write_csv
from diagnose_lwpd_e2_gate_causality import compose_rgb_y, score_row
from diagnose_lwpd_e2_information_attribution import (
    RESAMPLES, SEED, SETTINGS, crop_pool, edge_evidence, region_masks, structure, valid_support,
)
from diagnose_lwpd_e2_information_batch2 import BATCH1, regional_quality
from diagnose_lwpd_e2_mechanism import as_map, fuse
from run_dcfd_frozen import device_identity, quantize, source_pair
from run_e2_iccr_validation import cuda_device
from run_e2_mcrl_pilot import pending
from run_lwpd_e3a import archived_baseline, backbone, provenance
from run_qxs_reference_test1000 import METRICS, write_json
from train_OS import sha256_file


KINDS = ("shared", "own_only", "uncertain")
ENDPOINTS = ("FMI", "Qabf", "Nabf", "VIF")
MAX_PIXELS = 128
MIN_PIXELS = 16
EPS = 1e-12


def alignment(a, b):
    x, y, mag = a
    u, v, other = b
    return np.abs(x*u + y*v) / (mag*other + EPS)


def base_reference(parts, valid):
    evidence = []
    for feature in parts[::2]:
        # Remove the spatial replication of individual Haar LL cells before taking gradients.
        rms = feature.square().mean(dim=1, keepdim=True).sqrt()
        cell = F.avg_pool2d(rms, 2, ceil_mode=True)
        surface = F.interpolate(cell, size=rms.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        pixels = surface.cpu().numpy()
        scale = np.quantile(pixels[valid], .99) if valid.any() else 0.
        evidence.append(structure(np.clip(pixels * (255/max(scale, EPS)), 0., 255.), valid))
    cos = alignment(evidence[0][0], evidence[1][0])
    qualities = [r[1] for r in evidence]
    consensus = np.sqrt(qualities[0]*qualities[1]) * cos
    high, low = [], []
    for _, q, coherence in evidence:
        positive = valid & (q > EPS)
        high.append((positive & (q >= np.quantile(q[positive], .90)) & (coherence >= .50))
                    if positive.any() else positive)
        low.append(valid & (q <= np.median(q[valid])) if valid.any() else valid.copy())
    shared = high[0] & high[1] & (cos >= .80)
    uncertain = low[0] & low[1] & ~(high[0] | high[1])
    return consensus, (
        dict(shared=shared, own_only=high[0] & low[1] & ~high[1], uncertain=uncertain),
        dict(shared=shared, own_only=high[1] & low[0] & ~high[0], uncertain=uncertain),
    )


def bins(values, selected):
    x = values.ravel()
    return np.searchsorted(np.quantile(x[selected], [.25, .50, .75]), x, side="right")


def tile_labels(shape):
    h, w = shape
    return (np.arange(h)[:, None] * 2 // h) * 2 + np.arange(w)[None, :] * 2 // w


def matched_extremes(score, eligible, covariates, rng):
    selected = np.flatnonzero(eligible)
    if selected.size < MIN_PIXELS:
        return np.empty(0, dtype=int), np.empty(0, dtype=int)
    x = score.ravel()
    lo, hi = np.quantile(x[selected], [1/3, 2/3])
    if hi <= lo:
        return np.empty(0, dtype=int), np.empty(0, dtype=int)
    strata = tile_labels(score.shape).ravel()
    for covariate in covariates:
        strata = strata*4 + bins(covariate, selected)
    high, low = [], []
    for stratum in np.unique(strata[selected]):
        keep = selected[strata[selected] == stratum]
        upper, lower = keep[x[keep] >= hi], keep[x[keep] <= lo]
        count = min(upper.size, lower.size)
        if count:
            high.extend(rng.choice(upper, count, replace=False))
            low.extend(rng.choice(lower, count, replace=False))
    return np.asarray(high, dtype=int), np.asarray(low, dtype=int)


def matched_result(outcome, high, low):
    count = high.size
    if count < MIN_PIXELS:
        return dict(pairs=int(count), high_rate=None, low_rate=None, effect=None)
    values = outcome.ravel()
    high_rate, low_rate = float(values[high].mean()), float(values[low].mean())
    return dict(pairs=int(count), high_rate=high_rate, low_rate=low_rate, effect=high_rate-low_rate)


def associations(model, encoded, parts, diagnostics, image, consensus, valid, refs, regions, rng):
    rows, gate_rows = [], []
    for name, detail, pixels, ref in zip(MODALITIES, parts[1::2], image, refs):
        detected = edge_evidence(as_map(detail), valid)
        source = edge_evidence(pixels.astype(float) / 255, valid)
        for scale, ((_, target, _, _), (_, _, hit, _)) in enumerate(zip(source, detected)):
            eligible = target & regions["shared"]
            high, low = matched_extremes(consensus, eligible, (ref[0][2],), rng)
            rows.append(dict(modality=name, scale=("fine", "coarse")[scale],
                             shared_reference_edges=int(eligible.sum()),
                             **matched_result(hit, high, low)))
    device = encoded[0].device
    # Pure 2x2 cells separate independent source-reference categories.
    support = crop_pool(valid, device, F.avg_pool2d) == 1
    positive = crop_pool(regions["shared"], device, F.avg_pool2d) >= .5
    other_pixel_regions = regions["optical_only"] | regions["sar_only"] | regions["uncertain_texture"]
    other = crop_pool(other_pixel_regions, device, F.avg_pool2d) >= .5
    eligible = support & (positive ^ other)
    base = crop_pool(consensus, device, F.avg_pool2d)
    for name, feature, coefficient in zip(MODALITIES, encoded, ("optical_gates", "sar_coefficients")):
        bands, _ = model.haar(feature)
        for direction, raw, gate in zip(DIRECTIONS, bands[1:], diagnostics[coefficient].unbind(2)):
            energy = raw.square()
            weighted = ((energy * gate).sum(1)[0] / energy.sum(1)[0].clamp_min(1e-12)).cpu().numpy()
            strength = energy.sum(1)[0].cpu().numpy()
            for contrast, slider, controls in (
                ("gate_given_energy", weighted, (strength,)),
                ("base_given_gate_energy", base, (strength, weighted)),
                ("gate_given_base_energy", weighted, (strength, base)),
            ):
                high, low = matched_extremes(slider, eligible & (strength > EPS), controls, rng)
                gate_rows.append(dict(modality=name, direction=direction, contrast=contrast,
                                      **matched_result(positive, high, low)))
    return rows, gate_rows


def area_plan(masks, valid, rng):
    tile = tile_labels(valid.shape)
    candidates = {}
    for kind, region in masks.items():
        selected = []
        for block in range(4):
            group = tile == block
            active = np.flatnonzero(group & region)
            capacity = int((group & valid & ~region).sum())
            selected.extend(rng.permutation(active)[:capacity])
        candidates[kind] = rng.permutation(selected).astype(int)
    count = min(MAX_PIXELS, *(len(values) for values in candidates.values()))
    if count < MIN_PIXELS:
        return count, {}
    pairs = {}
    for kind, region in masks.items():
        target = candidates[kind][:count]
        random_picks = []
        for block in range(4):
            n = int((tile.ravel()[target] == block).sum())
            pool = np.flatnonzero((tile == block) & valid & ~region)
            random_picks.extend(rng.choice(pool, n, replace=False))
        pairs[kind] = {"target": target, "random": np.asarray(random_picks, dtype=int)}
    return count, pairs


def equal_energy_plan(detail, selection):
    flat = detail.double().square().sum(dim=(0, 1)).cpu().numpy().ravel()
    energies = {(kind, case): float(flat[ids].sum()) for kind, pair in selection.items() for case, ids in pair.items()}
    common = min(energies.values())
    return common, energies


def intervention(models, optical, sar, ycrcb, parts, masks, valid, refs, archived, rng, preview):
    support_rows, outcome_rows, effects = [], [], []
    baseline, _ = fuse(models, optical, parts)
    baseline_y = compose_rgb_y(quantize(baseline), ycrcb)[1]
    optical_u8, sar_u8 = quantize(optical), quantize(sar)
    if preview:
        Image.fromarray(baseline_y).save(preview / "E0_rgb_y.png")
    for i, (modality, regions) in enumerate(zip(MODALITIES, masks)):
        count, selection = area_plan(regions, valid, rng)
        if not selection:
            support_rows.append(dict(modality=modality, status="insufficient_area", pixels=count))
            continue
        detail = parts[2*i+1]
        common, energies = equal_energy_plan(detail, selection)
        if common <= EPS:
            support_rows.append(dict(modality=modality, status="zero_energy", pixels=count))
            continue
        all_scores = {}
        if preview:
            for name, mask in regions.items():
                Image.fromarray(mask.astype(np.uint8)*255).save(preview / f"{modality}_{name}_base_region.png")
        for kind, pair in selection.items():
            target_map = np.zeros(valid.size, dtype=bool)
            target_map[pair["target"]] = True
            target_map = target_map.reshape(valid.shape)
            local_fields = ("local_optical_edge_quality", "local_sar_edge_quality")
            baseline_local = regional_quality(baseline_y, refs, target_map)
            base_score = {**archived, **{key: baseline_local[key] for key in local_fields}}
            outcome_rows.append(dict(modality=modality, kind=kind, case="E0", **base_score))
            scores = {}
            for case, selected in pair.items():
                scale = float(np.sqrt(common/energies[kind, case]))
                weight = torch.zeros(valid.size, dtype=detail.dtype, device=detail.device)
                weight[torch.as_tensor(selected, device=detail.device)] = scale
                perturbation = detail * weight.reshape(valid.shape)
                changed = list(parts)
                changed[2*i+1] = detail - perturbation
                fused, _ = fuse(models, optical, changed)
                bgr, y = compose_rgb_y(quantize(fused), ycrcb)
                values = {key: value for key, value in score_row(case, y, optical_u8, sar_u8, refs).items()
                          if key in METRICS}
                local = regional_quality(y, refs, target_map)
                scores[case] = {**values, **{key: local[key] for key in local_fields}}
                actual = (changed[2*i+1] - detail).double().square().sum().item()
                if not np.isclose(actual, common, rtol=1e-5, atol=1e-10):
                    raise FloatingPointError("Perturbation energy did not match the specified dose")
                support_rows.append(dict(modality=modality, kind=kind, case=case, status="matched", pixels=count,
                                         unscaled_l2_squared=energies[kind, case], attenuation=scale,
                                         target_l2_squared=common, actual_l2_squared=actual,
                                         local_optical_pixels=local["local_optical_edge_pixels"],
                                         local_sar_pixels=local["local_sar_edge_pixels"]))
                outcome_rows.append(dict(modality=modality, kind=kind, case=case, **scores[case]))
                if preview:
                    Image.fromarray(bgr[:, :, ::-1]).save(preview / f"{modality}_{kind}_{case}_rgb.png")
                    Image.fromarray(np.rint(255 * weight.reshape(valid.shape).cpu().numpy()).astype(np.uint8)).save(
                        preview / f"{modality}_{kind}_{case}_weights.png")
            all_scores[kind] = base_score, scores
        # Use the common finite cohort across all six active conditions for each global metric.
        for key in (*METRICS, f"local_{modality}_edge_quality"):
            is_local = key.startswith("local_")
            if not is_local and any(s[key] is None for base, pair in all_scores.values()
                                    for s in (base, *pair.values())):
                continue
            excess = {}
            for kind, (base, pair) in all_scores.items():
                a, b, ref = pair["target"][key], pair["random"][key], base[key]
                if None in (a, b, ref):
                    continue
                excess[kind] = b-a
                effects.extend((
                    dict(modality=modality, kind=kind, contrast="E0_minus_target", metric=key, effect=ref-a),
                    dict(modality=modality, kind=kind, contrast="random_minus_target", metric=key, effect=b-a),
                ))
            if len(excess) == len(KINDS):
                for kind in ("shared", "own_only"):
                    effects.append(dict(modality=modality, kind=kind, contrast="excess_minus_uncertain",
                                        metric=key, effect=excess[kind]-excess["uncertain"]))
    return support_rows, outcome_rows, effects


def estimates(rows):
    rng = np.random.default_rng(SEED+14)
    groups, primary = defaultdict(list), defaultdict(list)
    for row in rows:
        values = groups[row["family"], row["comparison"], row["metric"]]
        if row["effect"] is not None:
            values.append(row["effect"])
    results = []
    for (family, key, metric), values in sorted(groups.items()):
        data = np.asarray(values)
        n = len(data)
        out = dict(family=family, comparison=key, metric=metric, n=n, mean=None, median=None,
                   positive_n=0, ci_low=None, ci_high=None, p=None, p_holm=None)
        if n:
            out.update(mean=float(data.mean()), median=float(np.median(data)), positive_n=int((data > 0).sum()))
        if n >= 2:
            boot = data[rng.integers(n, size=(RESAMPLES, n))].mean(axis=1)
            out["ci_low"], out["ci_high"] = map(float, np.quantile(boot, (.025, .975)))
            tested = (family in ("base_detail", "direction_complement")
                      or family == "ablation" and metric in (*ENDPOINTS, "local_optical_edge_quality", "local_sar_edge_quality")
                      and ("random_minus_target" in key or "excess_minus_uncertain" in key))
            if tested:
                null = (data * rng.choice([-1, 1], size=(RESAMPLES, n))).mean(axis=1)
                out["p"] = float((1 + (np.abs(null) >= abs(data.mean())-EPS).sum())/(RESAMPLES+1))
                primary[family].append(out)
        results.append(out)
    for items in primary.values():
        adjusted = 0.
        for rank, row in enumerate(sorted(items, key=lambda r: r["p"])):
            adjusted = max(adjusted, min(1., row["p"]*(len(items)-rank)))
            row["p_holm"] = adjusted
    return results


def report(path, stage, ids, results, matched):
    lines = ["# LWPD-E3 · 冻结 E2 的 Base–Detail 指导验证", "",
             f"阶段 {stage}，固定 val64 中的 {len(ids)} 景。Base 由 Haar 低频单元的空间响应插值得到。"
             "指标仅验证结构代理，不作为人工地物语义标签。", "",
             "阶段一将共有源边缘按 Base 共识强弱分组，在同景、同空间格、同源边缘强度分层内配对。"
             "另在方向 Gate 与原始子带能量分层后，比较 Base 共识对独立源图共有代理的补充区分度。"
             "配对差值均为高组减低组。", "",
             "阶段二使用 Base 定义的共有、本源独有和不确定三类。每个接收模态独立干预，"
             "同景三类及区外随机对照的像素数与扰动平方范数完全匹配。"
             "幅度缩放使用六个候选区域的共同最小能量，部分像素为衰减；局部质量在同一目标像素上评分。"
             "正的随机减目标差值表示定向衰减使该指标更低，Nabf 的好坏方向相反。", "",
             f"本批有效的同景三类×对照模态组数为 {matched}，阶段一不产生这一配对。"
             "区间按景重采样，主要检验按家族做 Holm 校正。", "",
             "| 家族 | 比较 | 指标 | 景数 | 平均差 | 95% CI | Holm p |",
             "| --- | --- | --- | ---: | ---: | ---: | ---: |"]
    def show(v):
        return "—" if v is None else f"{v:.5g}"
    for row in results:
        if row["family"] != "ablation" or row["metric"] in (*ENDPOINTS, "local_optical_edge_quality", "local_sar_edge_quality"):
            lines.append("| " + " | ".join(str(row[k]) for k in ("family", "comparison", "metric", "n"))
                         + f' | {show(row["mean"])} | {show(row["ci_low"])} 至 {show(row["ci_high"])} | {show(row["p_holm"])} |')
    lines.extend(("", "## 阶段三判读条件", "",
                  "先看 Base 强弱的召回差是否在尺度间稳定，再确认控制方向门控与能量后仍能区分独立的共有代理。"
                  "只有出现额外指导证据，且三类 Detail 在同剂量下的终图贡献有可重复差异，才进入差异化处理比较。"
                  "区间过宽或配对覆盖不足时记为证据不足。区域删除只衡量当前冻结模型对这些响应的使用，"
                  "能否从跨模态互补中获得增益需由阶段三另行验证。", ""))
    path.write_text("\n".join(lines)+"\n", encoding="utf-8")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("1", "2", "both"), default="both")
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--metric-profile", choices=("paper",), default="paper")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--scene-id", help="Single-scene smoke test")
    parser.add_argument("--preview-scene-ids", nargs="+", default=[])
    args = parser.parse_args()
    parent, splits, all_ids, previous = provenance()
    pairs = dict(zip(all_ids, splits["val"]))
    ids = [args.scene_id] if args.scene_id else all_ids
    if not set(args.preview_scene_ids) <= set(ids) or not set(ids) <= set(pairs):
        parser.error("Scene selection must be part of val64")
    archive, e2 = archived_baseline(all_ids)
    archived = {scene: {k: float(v) if np.isfinite(v) else None for k, v in zip(METRICS, row[0])}
                for scene, row in zip(all_ids, e2)}
    device = cuda_device(args.device)
    models = backbone(parent, device)
    encoder = models["encoder"]
    work = pending(args.output_dir)
    tables = defaultdict(list)
    effects = []
    matched = 0
    for i, scene in enumerate(ids, 1):
        _, _, ycrcb, (optical, sar) = source_pair(pairs[scene], device)
        images = quantize(optical), quantize(sar)
        valid = valid_support(images[1])
        encoded = [encoder.encoder_level1(encoder.patch_embed(image)) for image in (optical, sar)]
        parts, diag = encoder.lwpd(*encoded, sar_image=sar, return_diagnostics=True)
        consensus, base_masks = base_reference(parts, valid)
        rng = np.random.default_rng(np.random.SeedSequence([SEED, int(scene), 1]))
        if args.stage in ("1", "both"):
            refs = [structure(image, valid) for image in images]
            source_masks = region_masks(refs, valid, SETTINGS["default"])
            assoc, gate = associations(encoder.lwpd, encoded, parts, diag, images, consensus, valid, refs, source_masks, rng)
            for name, data in (("base_detail_association", assoc), ("direction_gate_complement", gate)):
                tables[name].extend(dict(scene_id=scene, **row) for row in data)
            effects.extend(dict(scene_id=scene, family="base_detail",
                                comparison=f'{r["modality"]}/{r["scale"]}', metric="edge_recall", effect=r["effect"])
                           for r in assoc)
            effects.extend(dict(scene_id=scene, family="direction_complement",
                                comparison=f'{r["modality"]}/{r["direction"]}/{r["contrast"]}',
                                metric="shared_proxy_rate", effect=r["effect"]) for r in gate)
        if args.stage in ("2", "both"):
            preview = work / "visualizations" / scene if scene in args.preview_scene_ids else None
            if preview:
                preview.mkdir(parents=True)
            # The ablation RNG is independent of running Stage 1 in the same process.
            ablation_rng = np.random.default_rng(np.random.SeedSequence([SEED, int(scene), 2]))
            support, scores, deltas = intervention(models, optical, sar, ycrcb, parts, base_masks, valid,
                                                    edge_regions(None, *images), archived[scene], ablation_rng, preview)
            for name, data in (("equal_area_energy_controls", support), ("counterfactual_metrics", scores),
                               ("counterfactual_deltas", deltas)):
                tables[name].extend(dict(scene_id=scene, **row) for row in data)
            matched += sum(r["status"] == "matched" for r in support) // 6
            effects.extend(dict(scene_id=scene, family="ablation",
                                comparison=f'{r["modality"]}/{r["kind"]}/{r["contrast"]}',
                                metric=r["metric"], effect=r["effect"]) for r in deltas)
        if i == 1 or i % 8 == 0 or i == len(ids):
            print(f"Stage {args.stage} {i}/{len(ids)}: {scene}", flush=True)
    results = estimates(effects)
    for name, rows in {**tables, "paired_statistics": results}.items():
        if rows:
            write_csv(work / f"{name}.csv", rows)
    report(work / "diagnosis.md", args.stage, ids, results, matched)
    write_json(work / "run_metadata.json", dict(
        stage=args.stage, dataset="QXS-SAROPT", split="val64", scene_ids=ids, **parent,
        split_manifest=previous["split_manifest"], split_manifest_sha256=previous["split_manifest_sha256"],
        baseline_csv=archive.as_posix(), baseline_csv_sha256=sha256_file(archive),
        batch1_metadata_sha256=sha256_file(BATCH1 / "run_metadata.json"), region_settings=SETTINGS["default"],
        base_proxy=dict(strong_quantile=.9, low_quantile=.5, coherence=.50, direction=.80),
        pixels_per_condition=[MIN_PIXELS, MAX_PIXELS], matched_scene_modality_groups=matched,
        seed=SEED, bootstrap_samples=RESAMPLES, metric_profile=args.metric_profile,
        output_policy="saved_rgb_uint8_then_y", precision="fp32_no_tf32",
        device=device_identity(device), script_sha256=sha256_file(Path(__file__)),
    ))
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    work.rename(args.output_dir)
    print(args.output_dir)


if __name__ == "__main__":
    main()
