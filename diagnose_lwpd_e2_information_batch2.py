"""Frozen LWPD-E2 regional deletion, Cross input attribution and interaction on val64."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path, WindowsPath

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from diagnose_cddfuse_lwpd_features import DATA, DIRECTIONS, MODALITIES, VARIANTS, edge_regions, write_csv
from diagnose_lwpd_e2_gate_causality import compose_rgb_y, score_row
from diagnose_lwpd_e2_information_attribution import (
    REGIONS, RESAMPLES, SEED, SETTINGS, crop_pool, ratio, region_masks, structure, valid_support,
)
from diagnose_lwpd_e2_mechanism import fuse
from lwpd import HaarDWT2D
from run_dcfd_frozen import device_identity, quantize, source_pair
from run_e2_iccr_validation import cuda_device
from run_e2_mcrl_pilot import pending
from run_qxs_reference_test1000 import METRICS, read_json, write_json
from test_OS import load_variant_models
from train_direct_fusion import sha256_file
from utils.dataset_os import manifest_pairs
from utils.fusion_metrics import FusionEvaluator


BATCH1 = Path("test_result/lwpd_e2_information_attribution_v1/train8000_val64_20261212")
MASKED = (*REGIONS, "weak_texture")
FACTORIAL = ("shared", "weak_texture")
CROSS_CASES = ("C1", "C2", "C3", "C4")
KEY_METRICS = ("FMI", "Qabf", "Nabf", "VIF", "local_optical_edge_quality", "local_sar_edge_quality")
BLOCK = 8


def load_baseline(batch1):
    archive = Path(batch1["stage_one_archive"])
    if sha256_file(archive) != batch1["archive_sha256"]:
        raise ValueError("Batch 1 source archive changed")
    path = archive.parent / "counterfactual.csv"
    result = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if (row["arm"], row["case"]) == ("lwpd", "E0"):
                result[row["scene_id"]] = {m: float(row[m]) if row[m] else None for m in METRICS}
    if set(result) != set(batch1["scene_ids"]):
        raise ValueError("Prior RGB-to-Y E0 archive does not cover the fixed val64")
    return result, dict(path=path.as_posix(), sha256=sha256_file(path))


def permuted_context(context, mode, rng):
    b, c, height, width = context.shape
    if mode == "C4":
        indices = torch.as_tensor(rng.permutation(height * width), device=context.device)
        return context.flatten(2).index_select(2, indices).reshape_as(context)
    rows, cols = height // BLOCK, width // BLOCK
    if rows * cols < 2:
        raise ValueError("C3 needs at least two full spatial blocks")
    used_h, used_w = rows * BLOCK, cols * BLOCK
    core = context[..., :used_h, :used_w]
    blocks = core.reshape(b, c, rows, BLOCK, cols, BLOCK).permute(0, 1, 2, 4, 3, 5)
    indices = rng.permutation(rows * cols)
    if np.array_equal(indices, np.arange(indices.size)):
        indices = np.roll(indices, 1)
    indices = torch.as_tensor(indices, device=context.device)
    rearranged = blocks.reshape(b, c, rows * cols, BLOCK, BLOCK).index_select(2, indices)
    out = context.clone()
    out[..., :used_h, :used_w] = rearranged.reshape(b, c, rows, cols, BLOCK, BLOCK).permute(
        0, 1, 2, 4, 3, 5).reshape_as(core)
    return out


def random_match(detail, target, valid, rng):
    # Match the perturbation energy ||D' - D|| squared, separately for each modality.
    energy = detail.double().square().sum(dim=(0, 1)).cpu().numpy().ravel()
    wanted = float(energy[target.ravel()].sum())
    weights = np.zeros_like(energy)
    if wanted <= 1e-12:
        return detail, wanted, 0., False, weights.reshape(target.shape)
    eligible = np.flatnonzero((valid & ~target).ravel() & (energy > 0))
    ordering = rng.permutation(eligible)
    cumulative = np.cumsum(energy[ordering])
    if not cumulative.size or cumulative[-1] < wanted:
        return detail, wanted, 0., False, weights.reshape(target.shape)
    last = int(np.searchsorted(cumulative, wanted))
    weights[ordering[:last]] = 1.
    previous = cumulative[last-1] if last else 0.
    weights[ordering[last]] = np.sqrt(np.clip((wanted-previous) / energy[ordering[last]], 0., 1.))
    field = torch.as_tensor(weights.reshape(target.shape), device=detail.device, dtype=detail.dtype)
    changed = detail * (1. - field)
    actual = (changed - detail).double().square().sum().item()
    return changed, wanted, actual, abs(actual - wanted) <= max(wanted * 1e-5, 1e-10), weights.reshape(target.shape)


def regional_quality(image, references, mask):
    gm, ga = FusionEvaluator.Qabf_getArray(image.astype(float))
    results = {}
    for modality in MODALITIES:
        magnitude, angle, edges = references[modality]
        support = edges & mask
        quality = FusionEvaluator.Qabf_getQabf(angle, magnitude, ga, gm)
        results[f"local_{modality}_edge_quality"] = float(quality[support].mean()) if support.any() else None
        results[f"local_{modality}_edge_pixels"] = int(support.sum())
    return results


def flow_rows(case, original, altered, masks):
    for name, tensor in altered.items():
        before = original[name]
        change = (tensor - before).square().mean(dim=1)[0].cpu().numpy().astype(float)
        total = change.sum()
        rms_map = tensor.square().mean(dim=1)[0].sqrt().cpu().numpy()
        original_map = before.square().mean(dim=1)[0].sqrt().cpu().numpy()
        ys, xs = np.indices(change.shape)
        for region, mask in masks.items():
            part = change[mask]
            local_base = original_map[mask]
            local_out = rms_map[mask]
            corr = None
            if part.size > 1 and min(local_base.std(), local_out.std()) > 1e-12:
                corr = float(np.corrcoef(local_base, local_out)[0, 1])
            yield dict(case=case, node=name, region=region, pixels=int(part.size),
                       delta_rms=float(np.sqrt(part.mean())) if part.size else None,
                       delta_energy_share=ratio(part.sum(), total),
                       spatial_rms_pearson=corr, delta_center_x=ratio((change[mask] * xs[mask]).sum(), part.sum()),
                       delta_center_y=ratio((change[mask] * ys[mask]).sum(), part.sum()))


def evaluate_scene(models, optical, sar, ycrcb, baseline_metrics, rng, preview):
    encoder = models["encoder"]
    lwpd = encoder.lwpd
    if lwpd.mode != "gated" or not isinstance(lwpd.haar, HaarDWT2D):
        raise ValueError("Expected the formal gated Haar LWPD-E2 checkpoint")
    inputs = [encoder.encoder_level1(encoder.patch_embed(image)) for image in (optical, sar)]
    parts, diagnostics = lwpd(*inputs, sar_image=sar, return_diagnostics=True)
    optical_u8, sar_u8 = quantize(optical), quantize(sar)
    valid = valid_support(sar_u8)
    masks = region_masks([structure(image, valid) for image in (optical_u8, sar_u8)], valid, SETTINGS["default"])
    refs = edge_regions(None, optical_u8, sar_u8)
    base_image, base_nodes = fuse(models, optical, parts)
    base_bgr, base_y = compose_rgb_y(quantize(base_image), ycrcb)
    baseline_routes = {**dict(zip(("optical_base", "optical_detail", "sar_base", "sar_detail"), parts)),
                       **base_nodes}
    rows = defaultdict(list)
    differences = {}
    gate_maps = {}
    score_masks = {**masks, "valid": valid}
    haar = lwpd.haar
    bands, sizes = zip(*(haar(tensor) for tensor in inputs))
    contexts = [torch.cat(group, dim=1) for group in bands]
    band_valid = crop_pool(valid, optical.device, F.avg_pool2d) == 1
    haar_masks = {name: (crop_pool(mask, optical.device, F.max_pool2d) > 0) & band_valid
                  for name, mask in score_masks.items()}

    def record(case, family, region, changed, active=True, **extra):
        if case == "E0":
            fused, nodes, bgr, scored = base_image, base_nodes, base_bgr, base_y
            values = dict(baseline_metrics)
        else:
            fused, nodes = fuse(models, optical, changed)
            bgr, scored = compose_rgb_y(quantize(fused), ycrcb)
            values = {k: v for k, v in score_row(case, scored, optical_u8, sar_u8, refs).items() if k in METRICS}
        float_delta = (fused - base_image)[0, 0]
        rows["counterfactual_metrics"].append(dict(
            case=case, family=family, region=region, active=int(active),
            output_delta_rms=float_delta.square().mean().sqrt().item(), **values, **extra,
        ))
        comparison_masks = score_masks if family in ("cross", "baseline") else {region: masks[region]}
        for name, mask in comparison_masks.items():
            rows["regional_output"].append(dict(case=case, region=name, active=int(active),
                                                **regional_quality(scored, refs, mask)))
        if case != "E0":
            routes = {**dict(zip(("optical_base", "optical_detail", "sar_base", "sar_detail"), changed)), **nodes}
            rows["regional_feature_flow"].extend(flow_rows(case, baseline_routes, routes, score_masks))
        if preview is not None:
            Image.fromarray(bgr[:, :, ::-1]).save(preview / f"{case}_rgb.png")
            if case != "E0":
                differences[case] = float_delta.abs().cpu().numpy()

    if preview is not None:
        preview.mkdir(parents=True)
        for name, mask in masks.items():
            Image.fromarray(mask.astype(np.uint8) * 255).save(preview / f"region_{name}.png")
    record("E0", "baseline", "valid", parts)
    for region in MASKED:
        mask = masks[region]
        mods = (0,) if region == "optical_only" else (1,) if region == "sar_only" else (0, 1)
        support = torch.as_tensor(mask, device=optical.device)
        detail_only, matched, base_only = list(parts), list(parts), list(parts)
        any_energy, all_matched = False, True
        for i in mods:
            detail = parts[2*i+1]
            detail_only[2*i+1] = detail.masked_fill(support, 0)
            fitted, target, actual, accepted, weights = random_match(detail, mask, valid, rng)
            matched[2*i+1] = fitted
            any_energy |= target > 1e-12
            all_matched &= accepted or target <= 1e-12
            rows["detail_information_attribution"].append(dict(
                region=region, modality=MODALITIES[i], target_pixels=int(mask.sum()),
                target_delta_l2_squared=target, matched_delta_l2_squared=actual,
                matched_pixels=int(np.count_nonzero(weights)), matched=int(accepted),
                relative_energy_error=abs(actual-target)/target if accepted else None,
            ))
            if preview is not None:
                Image.fromarray(np.rint(weights * 255).astype(np.uint8)).save(
                    preview / f"{region}_{MODALITIES[i]}_random_weights.png")
        record(f"detail_{region}", "detail", region, detail_only, any_energy)
        if all_matched and any_energy:
            record(f"random_{region}", "detail", region, matched)
        if region in FACTORIAL:
            for i in range(2):
                base_only[2*i] = parts[2*i].masked_fill(support, 0)
            both = tuple(base_only[i] if i % 2 == 0 else detail_only[i] for i in range(4))
            record(f"base_{region}", "branch", region, base_only, bool(mask.any()))
            record(f"both_{region}", "branch", region, both, bool(mask.any()))

    for i, modality in enumerate(MODALITIES):
        local, other = contexts[i], contexts[1-i]
        self_net = lwpd.optical_self_gate if i == 0 else lwpd.sar_self_gate
        cross_net = lwpd.optical_cross_gate if i == 0 else lwpd.sar_cross_gate
        self_logit = self_net(local)
        baseline_cross = cross_net(torch.cat((local, other), dim=1))
        baseline_gate = diagnostics["optical_gates" if i == 0 else "sar_coefficients"]

        def gate(cross):
            return torch.stack((lwpd.gate_floor + (1.-lwpd.gate_floor) * (self_logit + cross).sigmoid()).chunk(3, 1), 2)

        torch.testing.assert_close(gate(baseline_cross), baseline_gate)
        for case in ("C0", *CROSS_CASES):
            if case == "C0":
                logit = baseline_cross
            else:
                left = torch.zeros_like(local) if case == "C2" else local
                right = (torch.zeros_like(other) if case == "C1" else
                         permuted_context(other, case, rng) if case in ("C3", "C4") else other)
                logit = cross_net(torch.cat((left, right), dim=1))
            changed_gate = gate(logit)
            delta = changed_gate - baseline_gate
            tag = f"{modality}_{case}"
            for k, direction in enumerate(DIRECTIONS):
                raw = bands[i][k+1]
                old = baseline_gate[:, :, k]
                new = changed_gate[:, :, k]
                gdiff = delta[:, :, k]
                logit_diff = (logit - baseline_cross).chunk(3, 1)[k]
                for region, mask in haar_masks.items():
                    mask_tensor = torch.as_tensor(mask, device=raw.device)
                    subband = raw[..., mask_tensor]
                    g = gdiff[..., mask_tensor]
                    if g.numel():
                        e0 = subband.square().sum().item()
                        values = (g.mean().item(), g.abs().mean().item(),
                                  logit_diff[..., mask_tensor].abs().mean().item(),
                                  ratio((old[..., mask_tensor]*subband).square().sum().item(), e0),
                                  ratio((new[..., mask_tensor]*subband).square().sum().item(), e0))
                    else:
                        values = (None,) * 5
                    rows["cross_condition_attribution"].append(dict(
                        case=case, modality=modality, direction=direction, region=region,
                        cells=int(mask.sum()), **dict(zip(("gate_delta_mean", "gate_abs_delta_mean",
                            "cross_logit_abs_delta_mean", "baseline_retention", "retention"), values)),
                    ))
            if case == "C0":
                continue
            zeros = torch.zeros_like(bands[i][0])
            updated = haar.inverse((zeros, *(b * g for b, g in zip(bands[i][1:], changed_gate.unbind(2)))), sizes[i])
            changed = list(parts)
            changed[2*i+1] = updated
            record(tag, "cross", "valid", changed)
            if preview is not None:
                gate_maps[tag] = delta.abs().mean(dim=(0, 1, 2)).cpu().numpy()
    if preview is not None:
        scales = {}
        for name, maps in (("output", differences), ("gate", gate_maps)):
            maximum = max(float(x.max()) for x in maps.values())
            for case, array in maps.items():
                pixels = np.rint(255 * array / max(maximum, 1e-12)).astype(np.uint8)
                Image.fromarray(pixels).save(preview / f"{case}_{name}_abs_delta.png")
            scales[name] = maximum
        write_json(preview / "difference_scales.json", scales)
    return rows


def make_contrasts(tables):
    scene_data = defaultdict(dict)
    for row in tables["counterfactual_metrics"]:
        scene_data[row["scene_id"]][row["case"]] = row
    local = {(r["scene_id"], r["case"], r["region"]): r for r in tables["regional_output"]}
    result = []
    interactions = []

    def append(scene, region, family, name, formula, common_cases=None):
        data = scene_data[scene]
        comparison_cases = formula if common_cases is None else common_cases
        active = all(case in data and data[case]["active"] for case in comparison_cases)
        values = {}
        for metric in (*METRICS, "local_optical_edge_quality", "local_sar_edge_quality"):
            def value(case):
                return (local.get((scene, case, region), {}).get(metric) if metric.startswith("local_")
                        else data.get(case, {}).get(metric))
            terms = [value(case) for case in comparison_cases]
            values[metric] = (sum(value(case)*factor for case, factor in formula.items())
                              if active and all(term is not None for term in terms) else None)
        row = dict(scene_id=scene, family=family, contrast=name, region=region, **values)
        result.append(row)
        if family == "interaction":
            interactions.append(row)

    for scene, cases in scene_data.items():
        for region in MASKED:
            detail, random = f"detail_{region}", f"random_{region}"
            append(scene, region, "detail_removed", region, {"E0": 1, detail: -1})
            append(scene, region, "detail_vs_matched", region, {random: 1, detail: -1}, ("E0", detail, random))
        for modality in MODALITIES:
            common = ("E0", *(f"{modality}_{case}" for case in CROSS_CASES))
            for case in CROSS_CASES:
                for region in ("valid", *MASKED):
                    tag = f"{modality}_{case}"
                    append(scene, region, "cross", tag, {tag: 1, "E0": -1}, common)
        for region in FACTORIAL:
            b, d, bd = (f"{name}_{region}" for name in ("base", "detail", "both"))
            common = ("E0", b, d, bd)
            append(scene, region, "base_removed", region, {"E0": 1, b: -1}, common)
            append(scene, region, "joint_removed", region, {"E0": 1, bd: -1}, common)
            append(scene, region, "interaction", region, {b: 1, d: 1, bd: -1, "E0": -1}, common)
    return result, interactions


def selectivity(tables):
    grouped = defaultdict(dict)
    for row in tables["cross_condition_attribution"]:
        if row["case"] in ("C3", "C4") and row["region"] in ("shared", "uncertain_texture"):
            grouped[row["scene_id"], row["modality"], row["case"]][row["direction"], row["region"]] = row["gate_abs_delta_mean"]
    rows = []
    for (scene, modality, case), bucket in grouped.items():
        values = [bucket[direction, region] for direction in DIRECTIONS for region in ("shared", "uncertain_texture")]
        effect = float(np.mean([a-b for a, b in zip(values[::2], values[1::2])])) if None not in values else None
        rows.append(dict(scene_id=scene, family="cross_selectivity", contrast=f"{modality}_{case}",
                         region="shared_minus_uncertain", gate_abs_delta=effect))
    return rows


def summarize(contrasts):
    groups = defaultdict(list)
    for r in contrasts:
        for key in r.keys() - {"scene_id", "family", "contrast", "region"}:
            values = groups[r["family"], r["contrast"], r["region"], key]
            if r[key] is not None:
                values.append(r[key])
    rng = np.random.default_rng(SEED)
    estimates, primary = [], defaultdict(list)
    for (family, case, region, metric), values in sorted(groups.items()):
        data = np.asarray(values)
        n = len(data)
        row = dict(family=family, contrast=case, region=region, metric=metric, n=n,
                   mean=None, median=None, std=None, positive_n=0, negative_n=0, tied_n=0,
                   improvement_n=None, ci_low=None, ci_high=None, p_sign_flip=None, p_holm=None)
        if n:
            positive, negative = int((data > 0).sum()), int((data < 0).sum())
            # For E0-minus-deletion contrasts the direction describes the deletion, not its reverse.
            reverse = family in ("detail_removed", "detail_vs_matched", "base_removed", "joint_removed")
            improvement = (negative if (metric == "Nabf") != reverse else positive
                           ) if metric in KEY_METRICS and family not in ("interaction", "cross_selectivity") else None
            row.update(mean=float(data.mean()), median=float(np.median(data)), std=float(data.std()),
                       positive_n=positive, negative_n=negative, tied_n=n-positive-negative, improvement_n=improvement)
            if n >= 2:
                samples = data[rng.integers(n, size=(RESAMPLES, n))].mean(axis=1)
                row["ci_low"], row["ci_high"] = map(float, np.quantile(samples, (.025, .975)))
        principal = (
            family == "detail_vs_matched" and (metric in ("FMI", "Nabf", "Qabf", "VIF")
                                               or (case in ("optical_only", "sar_only")
                                                   and metric == f"local_{case.split('_')[0]}_edge_quality"))
            or family == "cross_selectivity"
            or family == "interaction" and metric in ("FMI", "Qabf", "Nabf", "VIF")
        )
        if principal:
            primary[family].append(row)
            if n >= 2:
                draws = (data * rng.choice([-1, 1], size=(RESAMPLES, n))).mean(axis=1)
                row["p_sign_flip"] = float((1 + (np.abs(draws) >= abs(data.mean()) - 1e-12).sum()) / (RESAMPLES + 1))
        estimates.append(row)
    for rows in primary.values():
        sorted_rows = sorted((r for r in rows if r["p_sign_flip"] is not None), key=lambda r: r["p_sign_flip"])
        running = 0.
        for i, row in enumerate(sorted_rows):
            running = max(running, min(1., row["p_sign_flip"] * (len(rows)-i)))
            row["p_holm"] = running
    return estimates


def report(path, ids, summary, human_n, checks):
    lines = ["# LWPD-E2 跨模态信息归因 · Batch 2", "",
             f"冻结正式 train8000 检查点，固定 val64 中 {len(ids)} 景，终图采用 paper RGB→Y。",
             f"沿用 Batch 1 默认区域定义。已有 {human_n}/40 个核验样本填写类别，"
             "本轮所有分区仍是结构代理，未用终图指标调整区域。", "",
             "Detail 屏蔽在区域内置零。独有区只处理对应模态，其余处理两源。"
             "随机对照在同景同模态的目标区外采样，匹配逐模态的扰动平方范数。"
             "最后一个随机像素可部分衰减。匹配不足的景不计入该配对。",
             f"各模态区域干预共 {checks[0]} 次非零目标，其中 {checks[1]} 次匹配成功。", "",
             "C1 置零 Cross 的对侧输入，C2 置零本侧输入，C3 打乱对侧 8×8 特征块，"
             "C4 联合打乱对侧特征格点，各通道使用同一置换。置零可能产生分布外响应。"
             "局部块置换与像素置换保留联合通道分布，仍可能改变局部特征连续性。"
             "Haar 支撑投影允许不同区域相交。", "",
             "Detail 删除差值定义为 E0−删除；等能量对照差值为随机删除−目标删除。"
             "Cross 差值为干预−E0。分支交互按删除损失定义为 I = Q(B删除)+Q(D删除)−Q(BD删除)−Q(E0)。"
             "置信区间重采样场景。等能量比较、Cross 空间选择性和分支交互各自做 Holm 校正。", "",
             "| 家族 | 条件 | 区域 | 指标 | 景数 | 平均差 | 95% CI | Holm p |",
             "| --- | --- | --- | --- | ---: | ---: | ---: | ---: |"]
    def cell(v):
        return "—" if v is None else f"{v:.5g}"
    for row in summary:
        key = row["metric"]
        if (row["family"] in ("detail_vs_matched", "interaction") and key in KEY_METRICS
                or row["family"] == "cross_selectivity"
                or row["family"] == "cross" and row["region"] == "valid" and key in ("FMI", "Qabf", "Nabf", "VIF")):
            lines.append("| " + " | ".join(str(row[k]) for k in ("family", "contrast", "region", "metric", "n"))
                         + f' | {cell(row["mean"])} | {cell(row["ci_low"])} 至 {cell(row["ci_high"])} | {cell(row["p_holm"])} |')
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cuda"], default="cuda")
    parser.add_argument("--metric-profile", choices=["paper"], default="paper")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--scene-id", help="Single-scene smoke test")
    parser.add_argument("--preview-scene-ids", nargs="+", default=[])
    args = parser.parse_args()
    batch1_path = BATCH1 / "run_metadata.json"
    meta = read_json(batch1_path)
    manifest = Path(meta["split_manifest"])
    chk = meta["checkpoints"]["lwpd"]
    checkpoint = Path(chk["checkpoint"])
    splits, _ = manifest_pairs(DATA, manifest)
    pairs = {pair[0].stem: pair for pair in splits["val"]}
    full_ids = meta["scene_ids"]
    if (len(full_ids) != 64 or full_ids != list(pairs)
        or sha256_file(checkpoint) != chk["checkpoint_sha256"]
        or sha256_file(manifest) != meta["split_manifest_sha256"]
        or meta["region_settings"]["default"] != list(SETTINGS["default"])
        or meta["reference_protocol"] != dict(metric_profile=args.metric_profile, output_policy="saved_rgb_uint8_then_y")):
        raise ValueError("Expected frozen Batch 1 checkpoint, split, regions and scoring protocol")
    ids = [args.scene_id] if args.scene_id else full_ids
    if not set(args.preview_scene_ids) <= set(ids) or not set(ids) <= set(pairs):
        parser.error("Selected scenes must be in this run and belong to val64")
    baseline, provenance = load_baseline(meta)
    audit_path = BATCH1 / "audit" / "human_review.csv"
    with audit_path.open(newline="", encoding="utf-8-sig") as f:
        human_n = sum(bool(r["human_class"].strip()) for r in csv.DictReader(f))
    work = pending(args.output_dir)
    device = cuda_device(args.device)
    with torch.serialization.safe_globals([WindowsPath]):
        models, _ = load_variant_models(checkpoint, args.device, requested=VARIANTS["lwpd"])
    tables = defaultdict(list)
    for i, scene in enumerate(ids, 1):
        _, _, ycrcb, (optical, sar) = source_pair(pairs[scene], device)
        preview = work / "visualizations" / scene if scene in args.preview_scene_ids else None
        rng = np.random.default_rng(np.random.SeedSequence([SEED, int(scene)]))
        new = evaluate_scene(models, optical, sar, ycrcb, baseline[scene], rng, preview)
        for name, rows in new.items():
            tables[name].extend(dict(scene_id=scene, **row) for row in rows)
        if i == 1 or i % 8 == 0 or i == len(ids):
            print(f"Batch 2 {i}/{len(ids)}: {scene}", flush=True)
    contrasts, interactions = make_contrasts(tables)
    cross = selectivity(tables)
    tables.update(counterfactual_deltas=contrasts, branch_interaction=interactions, cross_selectivity=cross,
                  paired_statistics=summarize([*contrasts, *cross]))
    for name, rows in tables.items():
        write_csv(work / f"{name}.csv", rows)
    matches = tables["detail_information_attribution"]
    report(work / "diagnosis.md", ids, tables["paired_statistics"], human_n,
           (sum(r["target_delta_l2_squared"] > 1e-12 for r in matches), sum(r["matched"] for r in matches)))
    write_json(work / "run_metadata.json", dict(
        batch=2, dataset="QXS-SAROPT", split="val64", scene_ids=ids,
        checkpoint=chk["checkpoint"], checkpoint_sha256=chk["checkpoint_sha256"],
        split_manifest=manifest.as_posix(), split_manifest_sha256=meta["split_manifest_sha256"],
        batch1_metadata=batch1_path.as_posix(), batch1_metadata_sha256=sha256_file(batch1_path),
        audit_filled=human_n, audit_sha256=sha256_file(audit_path), baseline_scores=provenance,
        region_settings=SETTINGS["default"], cross_block_size=BLOCK, random_seed=SEED,
        bootstrap_samples=RESAMPLES, metric_profile=args.metric_profile, output_policy="saved_rgb_uint8_then_y",
        precision="fp32_no_tf32", device=device_identity(device), script_sha256=sha256_file(Path(__file__)),
    ))
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    work.rename(args.output_dir)
    print(args.output_dir)


if __name__ == "__main__":
    main()
