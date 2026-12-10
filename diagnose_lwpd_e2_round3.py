"""Round 3: frozen LWPD-E2 boundary, texture, dose and spatial conditioning controls."""

import argparse
import csv
from pathlib import Path, WindowsPath

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from diagnose_cddfuse_lwpd_features import DATA, DIRECTIONS, MODALITIES, VARIANTS, edge_regions, write_csv
from diagnose_lwpd_e2_gate_causality import compose_rgb_y, score_row
from diagnose_lwpd_e2_information_attribution import REGIONS, SEED, SETTINGS, region_masks, structure, top_mask, valid_support
from diagnose_lwpd_e2_information_batch2 import BATCH1, permuted_context, regional_quality, summarize
from diagnose_lwpd_e2_mechanism import fuse
from lwpd import HaarDWT2D
from run_dcfd_frozen import device_identity, quantize, source_pair
from run_e2_iccr_validation import cuda_device
from run_e2_mcrl_pilot import pending
from run_qxs_reference_test1000 import METRICS, read_json, write_json
from test_OS import load_variant_models
from train_direct_fusion import sha256_file
from utils.dataset_os import manifest_pairs


BATCH2 = BATCH1.parent / "train8000_val64_batch2_20261212"
TEXTURES = ("sar_uncertain_aligned", "sar_uncertain_continuous", "sar_uncertain_weak")
DOSES = (.25, .50, .75, 1.)
SOFT_WIDTH = 3
SHIFT_MAX = 2
EPS = 1e-12


def texture_masks(refs, masks, valid):
    (ox, oy, om), oq, oc = refs[0]
    (sx, sy, sm), _, sc = refs[1]
    # Keep only the SAR-origin subset of Batch 2's union uncertain region.
    candidate = masks["uncertain_texture"] & top_mask(sm, valid) & (sc < .5)
    optical_support = top_mask(oq, valid, .85) & (oc >= .5)
    aligned = np.zeros_like(valid)
    h, w = valid.shape
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            if dy*dy + dx*dx > 4:
                continue
            target = np.s_[max(0, dy):min(h, h+dy), max(0, dx):min(w, w+dx)]
            source = np.s_[max(0, -dy):min(h, h-dy), max(0, -dx):min(w, w-dx)]
            cosine = np.abs(sx[target]*ox[source] + sy[target]*oy[source])
            aligned[target] |= optical_support[source] & (cosine >= .8*(sm[target]*om[source] + EPS))
    # SAR-only continuity proxy: connected fine edges near coarse-scale gradient support.
    return candidate, candidate & aligned


def split_uncertain(refs, masks, valid, sar_u8):
    candidate, first = texture_masks(refs, masks, valid)
    fine = top_mask(refs[1][0][2], valid, .85)
    coarse_image = cv2.GaussianBlur(sar_u8.astype(np.float64), (0, 0), 1.6)
    gx = cv2.Sobel(coarse_image, cv2.CV_64F, 1, 0)
    gy = cv2.Sobel(coarse_image, cv2.CV_64F, 0, 1)
    coarse = top_mask(np.hypot(gx, gy), valid, .85)
    neighborhood = cv2.dilate(coarse.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    track = fine & neighborhood
    _, labels, stats, _ = cv2.connectedComponentsWithStats(track.astype(np.uint8), connectivity=8)
    stable = track & (stats[:, cv2.CC_STAT_AREA][labels] >= 8)
    second = candidate & ~first & stable
    third = candidate & ~(first | second)
    return dict(zip(TEXTURES, (first, second, third)))


def soft_mask(mask):
    distance = cv2.distanceTransform(np.pad(mask.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    t = np.clip(distance / SOFT_WIDTH, 0., 1.)
    return t*t*(3.-2.*t)


def geometry(mask):
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    n = int(mask.sum())
    blocks = np.array([tile.sum() for band in np.array_split(mask, 4, 0) for tile in np.array_split(band, 4, 1)])
    return n, count-1, float(areas.max()/n) if n else 0., blocks / max(n, 1)


def spatial_control(target, valid, rng):
    n, count, largest, bins = geometry(target)
    if not n:
        return None, dict(matched=0, reason="empty_target")
    height, width = target.shape
    # Geometric selection is independent of feature amplitudes and output metrics.
    offsets = np.array([(dy, dx) for dy in range(-56, 57, 8) for dx in range(-56, 57, 8)
                        if 12 <= max(abs(dy), abs(dx))])
    best, best_score, record = None, None, dict(matched=0, reason="no_geometric_match")
    for index in rng.permutation(len(offsets)):
        dy, dx = map(int, offsets[index])
        moved = cv2.warpAffine(target.astype(np.uint8), np.float32([[1, 0, dx], [0, 1, dy]]),
                              (width, height), flags=cv2.INTER_NEAREST).astype(bool) & valid
        size = moved.sum()
        overlap = (moved & target).sum() / max(1, min(n, size))
        if not .9 <= size/n <= 1.1 or overlap > .35:
            continue
        _, components, fraction, distribution = geometry(moved)
        tv = float(np.abs(distribution - bins).sum() / 2)
        if abs(components-count) > max(2, .2*count) or abs(fraction-largest) > .15 or tv > .30:
            continue
        score = abs(size/n-1) + abs(components-count)/max(count, 1) + abs(fraction-largest) + tv + overlap
        if best_score is None or score < best_score:
            best, best_score = moved, score
            record = dict(matched=1, reason="matched", dy=dy, dx=dx, target_pixels=n, control_pixels=int(size),
                          target_components=count, control_components=components, target_largest_fraction=largest,
                          control_largest_fraction=fraction, spatial_grid_tv=tv, overlap_fraction=float(overlap))
    return best, record


def energy(feature, weight):
    return (feature * weight).double().square().sum().item()


def attenuate(feature, weight):
    return feature * (1. - weight)


def boundary_term(feature, weight):
    """Mask-gradient component of the discrete product rule, summed over channels."""
    vertical = (feature[..., 1:, :] + feature[..., :-1, :]) * .5 * weight.diff(dim=-2)
    horizontal = (feature[..., :, 1:] + feature[..., :, :-1]) * .5 * weight.diff(dim=-1)
    return vertical.double().square().sum().item() + horizontal.double().square().sum().item()


def safe_gate(lwpd, self_logit, cross_logit):
    return torch.stack((lwpd.gate_floor + (1.-lwpd.gate_floor) *
                        (self_logit + cross_logit).sigmoid()).chunk(3, 1), 2)


def archive_scores(meta):
    path = BATCH2 / "counterfactual_metrics.csv"
    previous = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            case = row["case"]
            if case == "E0" or case in {f"{branch}_{region}" for branch in ("base", "detail", "both")
                                        for region in ("shared", "weak_texture")}:
                previous[row["scene_id"], case] = {key: float(row[key]) if row[key] else None for key in METRICS}
    if not all((scene, case) in previous for scene in meta["scene_ids"] for case in
               ("E0", "base_shared", "detail_shared", "both_shared",
                "base_weak_texture", "detail_weak_texture", "both_weak_texture")):
        raise ValueError("Missing Batch 2 E0 or full-dose cells")
    return previous, dict(path=path.as_posix(), sha256=sha256_file(path))


def evaluate(models, optical, sar, ycrcb, scene, previous, stage, preview):
    encoder = models["encoder"]
    lwpd = encoder.lwpd
    if lwpd.mode != "gated" or not isinstance(lwpd.haar, HaarDWT2D):
        raise ValueError("Expected frozen LWPD-E2 gated Haar")
    sources = [encoder.encoder_level1(encoder.patch_embed(image)) for image in (optical, sar)]
    parts, diag = lwpd(*sources, sar_image=sar, return_diagnostics=True)
    o, s = quantize(optical), quantize(sar)
    valid = valid_support(s)
    refs = [structure(image, valid) for image in (o, s)]
    masks = region_masks(refs, valid, SETTINGS["default"])
    if stage in ("A", "both"):
        masks.update(split_uncertain(refs, masks, valid, s))
    edges = edge_regions(None, o, s)
    base, base_nodes = fuse(models, optical, parts)
    base_y = compose_rgb_y(quantize(base), ycrcb)[1]
    tables = {key: [] for key in ("counterfactual_metrics", "paired_effects", "boundary_controls",
                                  "texture_partition", "texture_equal_energy", "dose_interaction", "cross_spatial")}
    rng = np.random.default_rng(np.random.SeedSequence([SEED, int(scene), 3]))
    if preview is not None:
        preview.mkdir(parents=True)
        Image.fromarray(base_y).save(preview / "E0_rgb_y.png")
        for name, mask in masks.items():
            Image.fromarray(mask.astype(np.uint8)*255).save(preview / f"mask_{name}.png")

    def record(name, region, changed=None, archived=None, region_mask=None):
        if changed is None:
            output, nodes, image = base, base_nodes, base_y
        else:
            output, nodes = fuse(models, optical, changed)
            image = compose_rgb_y(quantize(output), ycrcb)[1]
        mask = masks.get(region, valid) if region_mask is None else region_mask
        metrics = previous[scene, archived] if archived else {
            key: value for key, value in score_row(name, image, o, s, edges).items() if key in METRICS}
        numbers = {**metrics, **{key: value for key, value in regional_quality(image, edges, mask).items()
                                if key.endswith("_quality")}}
        delta = (output-base)[0, 0].cpu().numpy().astype(np.float64)
        band = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(bool)
        gy = cv2.Sobel(delta, cv2.CV_64F, 0, 1, scale=1/8)
        gx = cv2.Sobel(delta, cv2.CV_64F, 1, 0, scale=1/8)
        def regional_rms(array_squared, area):
            return float(np.sqrt(array_squared[area].mean())) if area.any() else None
        tables["counterfactual_metrics"].append(dict(case=name, region=region, **numbers,
            float_delta_rms=float(np.sqrt(np.mean(delta**2))),
            boundary_gradient_delta_rms=regional_rms(gx*gx + gy*gy, band & valid),
            region_delta_rms=regional_rms(delta**2, mask & valid),
            outside_region_delta_rms=regional_rms(delta**2, ~mask & valid)))
        if preview is not None and changed is not None:
            Image.fromarray(image).save(preview / f"{name}_rgb_y.png")
        return numbers, output, nodes

    def contrast(family, name, region, terms):
        # All terms in a contrast belong to the same scene and region.
        values = {}
        for key in terms[0][1]:
            v = [value[key] for _, value in terms]
            values[key] = float(sum(k*x for (k, _), x in zip(terms, v))) if None not in v else None
        tables["paired_effects"].append(dict(family=family, contrast=name, region=region, **values))

    base_metrics = {region: record(f"E0_{region}", region, archived="E0")[0]
                    for region in ("valid", *masks)}
    if stage in ("A", "both"):
        for name in TEXTURES:
            tables["texture_partition"].append(dict(region=name, pixels=int(masks[name].sum()),
                                                    fraction_of_sar_uncertain=int(masks[name].sum()) /
                                                    max(1, sum(int(masks[x].sum()) for x in TEXTURES))))
        for region in (*REGIONS, *TEXTURES):
            target = masks[region]
            moved, match = spatial_control(target, valid, rng)
            modalities = ((0,) if region == "optical_only" else (1,)
                          if region == "sar_only" or region in TEXTURES else (0, 1))
            device = optical.device
            hard = torch.as_tensor(target.astype(np.float32), device=device)
            soft = torch.as_tensor(soft_mask(target), device=device)
            control = torch.as_tensor(soft_mask(moved), device=device) if moved is not None else None
            if preview is not None and moved is not None:
                Image.fromarray(moved.astype(np.uint8)*255).save(preview / f"shifted_mask_{region}.png")
            variations = {case: list(parts) for case in ("hard", "soft", "matched_target", "matched_control")}
            nonzero, match_nonzero = False, control is not None
            for i in modalities:
                idx = 2*i+1
                feature = parts[idx]
                hard_energy, soft_energy = energy(feature, hard), energy(feature, soft)
                common = min(hard_energy, soft_energy)
                control_energy = energy(feature, control) if control is not None else 0.
                shared_energy = min(common, control_energy)
                nonzero |= common > EPS
                match_nonzero &= shared_energy > EPS
                fields = dict(hard=hard*np.sqrt(common/max(hard_energy, EPS)),
                              soft=soft*np.sqrt(common/max(soft_energy, EPS)))
                if control is not None:
                    fields.update(matched_target=soft*np.sqrt(shared_energy/max(soft_energy, EPS)),
                                  matched_control=control*np.sqrt(shared_energy/max(control_energy, EPS)))
                for case, field in fields.items():
                    variations[case][idx] = attenuate(feature, field)
                    tables["boundary_controls"].append(dict(
                        region=region, modality=MODALITIES[i], case=case,
                        perturbation_l2_squared=energy(feature, field), mask_gradient_term_energy=boundary_term(feature, field),
                        unrestricted_hard_energy=hard_energy, unrestricted_soft_energy=soft_energy, **match))
            if not nonzero:
                continue
            hard_score = record(f"hard_{region}", region, variations["hard"])[0]
            soft_score = record(f"soft_{region}", region, variations["soft"])[0]
            for case, score in (("hard", hard_score), ("soft", soft_score)):
                contrast("boundary_deletion", case, region, ((1, base_metrics[region]), (-1, score)))
            contrast("boundary_form", "hard_minus_soft_loss", region, ((1, soft_score), (-1, hard_score)))
            if match_nonzero:
                target_score = record(f"matched_target_{region}", region, variations["matched_target"])[0]
                random_score = record(f"matched_control_{region}", region, variations["matched_control"])[0]
                contrast("detail_vs_matched", region, region, ((1, random_score), (-1, target_score)))

        # A direct three-way comparison controls total SAR perturbation dose across classes.
        sar_detail = parts[3]
        texture_weights = {name: torch.as_tensor(soft_mask(masks[name]), device=sar.device) for name in TEXTURES}
        texture_energies = {name: energy(sar_detail, field) for name, field in texture_weights.items()}
        common_texture_energy = min(texture_energies.values())
        equal_scores = {}
        if common_texture_energy > EPS:
            for name, weight in texture_weights.items():
                field = weight*np.sqrt(common_texture_energy/texture_energies[name])
                altered = (*parts[:3], attenuate(sar_detail, field))
                actual = energy(sar_detail, field)
                tables["texture_equal_energy"].append(dict(region=name, status="matched",
                    native_soft_l2_squared=texture_energies[name], common_target_l2_squared=common_texture_energy,
                    actual_perturbation_l2_squared=actual))
                equal_scores[name] = record(f"same_dose_{name}", name, altered)[0]
                contrast("texture_equal_dose", name, name, ((1, base_metrics[name]), (-1, equal_scores[name])))
            weak = TEXTURES[-1]
            for name in TEXTURES[:-1]:
                # Global metrics compare both masks directly. Local metrics compare their
                # respective baseline-referenced losses because supports are different.
                contrast("texture_dose_difference", f"{name}_minus_weak", name, (
                    (1, base_metrics[name]), (-1, equal_scores[name]), (-1, base_metrics[weak]), (1, equal_scores[weak])))
        else:
            for name, value in texture_energies.items():
                tables["texture_equal_energy"].append(dict(region=name, status="empty_or_zero_class",
                    native_soft_l2_squared=value, common_target_l2_squared=common_texture_energy,
                    actual_perturbation_l2_squared=None))

        for region in ("shared", "weak_texture"):
            mask = torch.as_tensor(masks[region], dtype=optical.dtype, device=optical.device)
            if not mask.any():
                continue
            for dose in DOSES:
                results = {}
                for case, which in (("base", (0, 2)), ("detail", (1, 3)), ("both", (0, 1, 2, 3))):
                    changed = tuple(attenuate(p, dose*mask) if i in which else p for i, p in enumerate(parts))
                    archived = f"{case}_{region}" if dose == 1. else None
                    results[case] = record(f"dose{dose:g}_{region}_{case}", region, changed, archived)
                    contrast("dose_main", f"{case}_{dose:g}", region, ((1, base_metrics[region]), (-1, results[case][0])))
                contrast("interaction", f"dose_{dose:g}", region, (
                    (1, results["base"][0]), (1, results["detail"][0]), (-1, results["both"][0]), (-1, base_metrics[region])))
                # Same mixed-residual sign across all internal stages and float output.
                for node in ("base_fuse_output", "detail_fuse_output", "decoder_concat", "decoder_reduced", "output"):
                    before = base_nodes[node]
                    b, d, bd = (results[name][2][node] for name in ("base", "detail", "both"))
                    residual = (bd-b) - (d-before)
                    rms = lambda a: a.square().mean().sqrt().item()
                    tables["dose_interaction"].append(dict(region=region, dose=dose, node=node,
                                                          mixed_residual_rms=rms(residual),
                                                          base_delta_rms=rms(b-before), detail_delta_rms=rms(d-before),
                                                          joint_delta_rms=rms(bd-before)))

    if stage in ("B", "both"):
        haar = lwpd.haar
        bands, sizes = zip(*(haar(x) for x in sources))
        contexts = [torch.cat(group, 1) for group in bands]
        h, w = contexts[0].shape[-2:]
        guard = SHIFT_MAX + 2
        if min(h, w) <= 2*guard:
            raise ValueError("Feature map too small for shared spatial guard")
        inner = torch.zeros((h, w), dtype=torch.bool, device=optical.device)
        inner[guard:-guard, guard:-guard] = True
        inner_image = inner.repeat_interleave(2, 0).repeat_interleave(2, 1)[:o.shape[0], :o.shape[1]].cpu().numpy()
        guard_valid = inner_image & valid
        base_guard = record("E0_cross_guard", "valid", archived="E0", region_mask=guard_valid)[0]
        # Haar support is tied to the same interior for all conditions.
        def project(mask):
            m = torch.as_tensor(mask.astype(np.float32), device=optical.device)[None, None]
            ph, pw = m.shape[-2:]
            if ph % 2 or pw % 2:
                m = F.pad(m, (0, pw % 2, 0, ph % 2), mode="replicate")
            return F.max_pool2d(m, 2)[0, 0].bool() & inner
        for i, modality in enumerate(MODALITIES):
            own, other = contexts[i], contexts[1-i]
            self_net = lwpd.optical_self_gate if i == 0 else lwpd.sar_self_gate
            cross_net = lwpd.optical_cross_gate if i == 0 else lwpd.sar_cross_gate
            self_logit = self_net(own)
            original = diag["optical_gates" if i == 0 else "sar_coefficients"]
            torch.testing.assert_close(safe_gate(lwpd, self_logit, cross_net(torch.cat((own, other), 1))), original)
            conditions = [(f"shift{d}_{axis}_{sign:+d}", d, axis, sign) for d in (1, 2)
                          for axis in ("x", "y") for sign in (-1, 1)]
            conditions += [("block", 0, "", 0), ("point", 0, "", 0)]
            grouped = {}
            for name, dose, axis, sign in conditions:
                if dose:
                    replaced = torch.roll(other, shifts=dose*sign, dims=-1 if axis == "x" else -2)
                    group = f"shift{dose}"
                else:
                    replaced = other.clone()
                    replaced[..., guard:-guard, guard:-guard] = permuted_context(
                        other[..., guard:-guard, guard:-guard], "C3" if name == "block" else "C4", rng)
                    group = name
                cross = cross_net(torch.cat((own, replaced), 1))
                altered = torch.where(inner, safe_gate(lwpd, self_logit, cross), original)
                changed = list(parts)
                changed[2*i+1] = haar.inverse((torch.zeros_like(bands[i][0]), *(
                    raw*gate for raw, gate in zip(bands[i][1:], altered.unbind(2)))), sizes[i])
                label = f"{modality}_{name}"
                scores, _, _ = record(label, "valid", changed, region_mask=guard_valid)
                abs_delta = (altered-original).abs()
                region_means = {}
                for region in ("valid", *REGIONS):
                    mask = project(guard_valid if region == "valid" else masks[region] & guard_valid)
                    values = abs_delta[..., mask]
                    direction_stats = values.mean(dim=(0, 1, 3)).tolist() if values.numel() else [None]*3
                    region_means[region] = float(np.mean(direction_stats)) if values.numel() else None
                    for k, (direction, value) in enumerate(zip(DIRECTIONS, direction_stats)):
                        raw = bands[i][k+1][..., mask]
                        raw_energy = raw.square().sum().item()
                        retention = ((raw*altered[:, :, k][..., mask]).square().sum().item()/raw_energy
                                     if raw_energy > EPS else None)
                        baseline_retention = ((raw*original[:, :, k][..., mask]).square().sum().item()/raw_energy
                                              if raw_energy > EPS else None)
                        tables["cross_spatial"].append(dict(modality=modality, case=name, group=group,
                                                          region=region, direction=direction, cells=int(mask.sum()),
                                                          gate_abs_delta=value, baseline_retention=baseline_retention,
                                                          retention=retention))
                grouped.setdefault(group, []).append((scores, region_means))
            for group, rows in grouped.items():
                scores = {key: float(np.mean([item[0][key] for item in rows]))
                          if all(item[0][key] is not None for item in rows) else None for key in base_guard}
                contrast("spatial_output", f"{modality}_{group}", "valid", ((1, scores), (-1, base_guard)))
                for comp in ("uncertain_texture", f"{modality}_only"):
                    values = [(r["shared"], r[comp]) for _, r in rows]
                    effect = float(np.mean([a-b for a, b in values])) if all(None not in x for x in values) else None
                    tables["paired_effects"].append(dict(family="cross_selectivity", contrast=f"{modality}_{group}",
                                                        region=f"shared_minus_{comp}", gate_abs_delta=effect))
    return tables


def make_report(path, stage, ids, estimates, human_n):
    contrasts = ("boundary_deletion", "boundary_form", "detail_vs_matched", "interaction",
                 "spatial_output", "cross_selectivity", "texture_equal_dose", "texture_dose_difference")
    keys = ("FMI", "Qabf", "Nabf", "VIF", "local_sar_edge_quality", "gate_abs_delta")
    lines = ["# LWPD-E2 第三轮冻结机制验证", "", f"阶段 {stage}，{len(ids)} 景固定 val64。终图用 paper RGB→Y。", "",
             "原始区域沿用 Batch 1/2 的代理定义。SAR 不确定纹理仅取 SAR 自身触发的子集，"
             "按近邻光学方向对应、无对应但存在 SAR 跨尺度连通边缘、两者皆弱的顺序互斥归类。"
             f"这些类别仍是结构代理，当前 40 个核验样本中有 {human_n} 个已填人工标签。"
             "三类纹理另做同景同 SAR 能量的直接对照，以最小可用扰动能量为共同剂量，"
             "任一组无能量时剔除三方配对。跨区域局部质量比较使用各自相对基线的变化。", "",
             "软边界使用 3 像素内侧平滑过渡。硬/软比较逐模态匹配 Detail 扰动平方范数。"
             "空间对照用不环绕的整区平移，与目标比较有效面积、连通分量、最大连通分量占比"
             "及 4×4 网格占用分布；允许有限重叠，实际比例见 CSV。没有几何匹配的景只保留硬/软比较。", "",
             "边界 CSV 记录特征离散乘积法则中由掩码梯度引入的项；"
             "终图 CSV 记录浮点输出扰动在掩码边界上的梯度 RMS。", "",
             "剂量实验按 25%、50%、75%、100% 分别缩减 Base、Detail 或两者。"
             "内部混合残差以共同 E0 为参照。终图交互使用删除损失约定。"
             "100% 条件的全图评分复用 Batch 2，局部评分与内部响应重新提取。", "",
             "Cross 干预只改对侧输入。在共同内部支撑上比较四向小平移、8×8 块置换和联合通道格点置换。"
             "平移剂量每景先平均四方向。置换仅重排内部对侧特征，保留其通道联合分布。"
             "输出门控在公共内部支撑外保持 E0，以隔离卷绕边界。"
             "这些干预仍可能改变局部连续性。覆盖、配对区间和校正结果见下。", "",
             "| 比较 | 条件 | 区域 | 指标 | 景数 | 平均差 | 95% CI | Holm p |",
             "| --- | --- | --- | --- | ---: | ---: | ---: | ---: |"]
    def cell(value):
        return "—" if value is None else f"{value:.5g}"
    for row in estimates:
        if row["family"] in contrasts and row["metric"] in keys:
            lines.append("| " + " | ".join(str(row[k]) for k in ("family", "contrast", "region", "metric", "n"))
                         + f' | {cell(row["mean"])} | {cell(row["ci_low"])} 至 {cell(row["ci_high"])} | {cell(row["p_holm"])} |')
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["A", "B", "both"], required=True)
    parser.add_argument("--device", choices=["cuda"], default="cuda")
    parser.add_argument("--metric-profile", choices=["paper"], default="paper")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--scene-id", help="Single-scene smoke test")
    parser.add_argument("--preview-scene-ids", nargs="+", default=[])
    args = parser.parse_args()
    metadata = BATCH2 / "run_metadata.json"
    meta = read_json(metadata)
    first = read_json(BATCH1 / "run_metadata.json")
    manifest = Path(meta["split_manifest"])
    checkpoint = Path(meta["checkpoint"])
    splits, _ = manifest_pairs(DATA, manifest)
    pairs = {p[0].stem: p for p in splits["val"]}
    ids = meta["scene_ids"]
    if (ids != list(pairs) or ids != first["scene_ids"] or len(ids) != 64
        or sha256_file(manifest) != meta["split_manifest_sha256"]
        or sha256_file(checkpoint) != meta["checkpoint_sha256"]
        or meta["checkpoint_sha256"] != first["checkpoints"]["lwpd"]["checkpoint_sha256"]
        or meta["region_settings"] != list(SETTINGS["default"]) or meta["metric_profile"] != args.metric_profile
        or meta["output_policy"] != "saved_rgb_uint8_then_y"):
        raise ValueError("Expected the archived train8000 Batch 1 and Batch 2 protocol")
    previous, provenance = archive_scores(meta)
    human_path = BATCH1 / "audit" / "human_review.csv"
    with human_path.open(newline="", encoding="utf-8-sig") as handle:
        human_n = sum(bool(row["human_class"].strip()) for row in csv.DictReader(handle))
    ids = [args.scene_id] if args.scene_id else ids
    if not set(args.preview_scene_ids) <= set(ids) or not set(ids) <= set(pairs):
        parser.error("Selected scenes must belong to this val64 run")
    work = pending(args.output_dir)
    device = cuda_device(args.device)
    with torch.serialization.safe_globals([WindowsPath]):
        models, _ = load_variant_models(checkpoint, args.device, requested=VARIANTS["lwpd"])
    tables = {}
    for i, scene in enumerate(ids, 1):
        _, _, ycrcb, (o, s) = source_pair(pairs[scene], device)
        preview = work / "visualizations" / scene if scene in args.preview_scene_ids else None
        for name, rows in evaluate(models, o, s, ycrcb, scene, previous, args.stage, preview).items():
            tables.setdefault(name, []).extend(dict(scene_id=scene, **row) for row in rows)
        if i == 1 or i % 8 == 0 or i == len(ids):
            print(f"Round 3 {args.stage} {i}/{len(ids)}: {scene}", flush=True)
    estimates = summarize(tables["paired_effects"])
    for name, rows in {**tables, "paired_statistics": estimates}.items():
        if rows:
            write_csv(work / f"{name}.csv", rows)
    make_report(work / "diagnosis.md", args.stage, ids, estimates, human_n)
    write_json(work / "run_metadata.json", dict(
        round=3, stage=args.stage, dataset="QXS-SAROPT", split="val64", scene_ids=ids,
        checkpoint=meta["checkpoint"], checkpoint_sha256=meta["checkpoint_sha256"],
        split_manifest=meta["split_manifest"], split_manifest_sha256=meta["split_manifest_sha256"],
        batch2_metadata=metadata.as_posix(), batch2_metadata_sha256=sha256_file(metadata),
        human_audit_filled=human_n, human_audit_sha256=sha256_file(human_path),
        reused_scores=provenance, dose_levels=list(DOSES), soft_boundary_pixels=SOFT_WIDTH,
        cross_shift_haar_cells=[1, 2], cross_guard_haar_cells=SHIFT_MAX+2,
        region_settings=SETTINGS["default"], spatial_match=dict(area_ratio=[.9, 1.1], max_overlap=.35,
            max_component_count_difference_fraction=.2, min_component_count_tolerance=2,
            max_largest_component_fraction_difference=.15, max_grid_total_variation=.3),
        random_seed=SEED, precision="fp32_no_tf32", metric_profile=args.metric_profile,
        output_policy=meta["output_policy"], device=device_identity(device),
        script_sha256=sha256_file(Path(__file__)),
    ))
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    work.rename(args.output_dir)
    print(args.output_dir)


if __name__ == "__main__":
    main()
