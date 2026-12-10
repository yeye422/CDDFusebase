"""Frozen matched train8000 LWPD-E2 structure and branch diagnostics on fixed val64."""

import argparse
import csv
from pathlib import Path, WindowsPath

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from diagnose_cddfuse_lwpd_features import (
    DATA, DIRECTIONS, MANIFEST, MODALITIES, OUTPUT, VARIANTS, comparison, edge_regions,
    interface_stats, spatial_rms, write_csv,
)
from diagnose_lwpd_e2_gate_causality import (
    FORMAL_ARCHIVE, OUTPUT_ROOT as GATE_OUTPUT, TRAIN8000_MANIFEST, compose_rgb_y,
    distribution, grouped_summary, paired_deltas, score_row, tensor_distribution,
)
from lwpd import HaarDWT2D
from run_dcfd_frozen import device_identity, quantize, source_pair
from run_e2_iccr_validation import cuda_device
from run_e2_mcrl_pilot import pending
from run_qxs_reference_test1000 import read_json, write_json
from test_OS import load_variant_models
from train_direct_fusion import sha256_file
from utils.dataset_os import manifest_pairs
from utils.Evaluator import PaperEvaluator


GATES = {"E1": (0, "self"), "E2": (1, "self"), "E3": (0, "cross"), "E4": (1, "cross")}
BRANCHES = {"base_bypass": (True, False), "detail_bypass": (False, True), "both_bypass": (True, True)}
CASES = ("E0", *GATES, *BRANCHES)
CACHE = GATE_OUTPUT / "train8000_val64_focused_20261211"
CACHE_CASES = {"E0": "E0", "E1": "self_only", "E3": "cross_only"}
EPS = 1e-12


def corr(a, b):
    if a.size < 2 or min(a.std(), b.std()) <= EPS:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def divide(a, b):
    return float(a / b) if b > EPS else None


def gradient(image, sigma):
    smooth = cv2.GaussianBlur(image, (0, 0), sigma)
    x = cv2.Sobel(smooth, cv2.CV_64F, 1, 0, ksize=3)
    y = cv2.Sobel(smooth, cv2.CV_64F, 0, 1, ksize=3)
    return x, y, np.hypot(x, y)


def direction_similarity(a, b, mask):
    x, y, mag = a
    u, v, other_mag = b
    keep = mask & (mag > EPS) & (other_mag > EPS)
    return float(np.mean(np.abs(x[keep] * u[keep] + y[keep] * v[keep]) /
                         (mag[keep] * other_mag[keep]))) if keep.any() else None


def top_mask(values, valid, quantile=.9):
    positive = valid & (values > EPS)
    return positive & (values >= np.quantile(values[positive], quantile)) if positive.any() else positive


def structure(image, valid):
    image = image.astype(float) / 255
    fine, coarse = gradient(image, .7), gradient(image, 1.6)
    x, y, magnitude = fine
    xx, yy, xy = (cv2.GaussianBlur(g, (0, 0), 1.5) for g in (x*x, y*y, x*y))
    coherence = np.hypot(xx - yy, 2 * xy) / (xx + yy + EPS)
    agreement = np.abs(x * coarse[0] + y * coarse[1]) / (magnitude * coarse[2] + EPS)
    scale = np.median(magnitude[valid & (magnitude > EPS)]) if (valid & (magnitude > EPS)).any() else 1.
    quality = (magnitude / (magnitude + scale)) * coherence * agreement
    return fine, quality, coherence


def source_regions(optical, sar):
    # Erode provisional sensor support before comparing smoothed local gradients.
    valid = cv2.erode((sar != 0).astype(np.uint8), np.ones((11, 11), np.uint8),
                      borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    data = [structure(image, valid) for image in (optical, sar)]
    strong = [top_mask(q, valid) & (coherence >= .5) for _, q, coherence in data]
    o, s = strong
    og, sg = (values[0] for values in data)
    alignment = np.abs(og[0]*sg[0] + og[1]*sg[1]) / (og[2]*sg[2] + EPS)
    shared = o & s & (alignment >= .8)
    uncertain = np.logical_or.reduce([
        top_mask(g[2], valid) & (coherence < .5) for g, _, coherence in data
    ]) & ~(o | s)
    weak = valid.copy()
    for g, _, _ in data:
        if valid.any():
            weak &= g[2] <= np.median(g[2][valid])
    masks = dict(shared=shared, optical_only=o & ~s, sar_only=s & ~o,
                 uncertain_texture=uncertain, weak_texture=weak & ~(o | s | uncertain), valid=valid)
    return data, masks


def as_map(tensor):
    return spatial_rms(tensor)[0].cpu().numpy().astype(float)


def norm_map(array, valid):
    # MS-SSIM compares spatial organization, with each map scaled independently.
    scale = np.quantile(array[valid], .99) if valid.any() else 0.
    return np.where(valid, np.clip(array * 255 / max(float(scale), EPS), 0, 255), 0)


def pair_quality(a, b, maps, mask):
    valid = torch.as_tensor(mask, device=a.device)
    if valid.any():
        values = comparison(a[..., valid], b[..., valid])
    else:
        values = dict(cosine=None, pearson=None)
    ma, mb = maps
    ga, gb = gradient(ma, .7), gradient(mb, .7)
    ea, eb = top_mask(ga[2], mask), top_mask(gb[2], mask)
    values.update(spatial_rms_pearson=corr(ma[mask], mb[mask]),
                  gradient_direction=direction_similarity(ga, gb, mask & (ea | eb)),
                  edge_iou=divide((ea & eb).sum(), (ea | eb).sum()),
                  spatial_ms_ssim=PaperEvaluator._ms_ssim_pair(norm_map(ma, mask), norm_map(mb, mask))
                  if ea.any() and eb.any() else None)
    return values


def region_rows(node, modality, array, source, masks):
    valid = masks["valid"]
    energy = np.square(array)
    full_energy = energy[valid].sum()
    g = gradient(array, .7)
    for region, mask in masks.items():
        values = energy[mask]
        source_gradient, quality, _ = source
        yield dict(node=node, modality=modality, region=region, pixels=int(mask.sum()),
                   rms=float(np.sqrt(values.mean())) if values.size else None,
                   energy_share=divide(values.sum(), full_energy),
                   activation_quality_pearson=corr(array[mask], quality[mask]),
                   gradient_quality_pearson=corr(g[2][mask], quality[mask]),
                   source_gradient_direction=direction_similarity(g, source_gradient, mask & (quality > EPS)))


def crop_pool(array, device, reducer):
    x = torch.as_tensor(array, dtype=torch.float32, device=device)[None, None]
    h, w = array.shape
    if h % 2 or w % 2:
        x = F.pad(x, (0, w % 2, 0, h % 2), mode="replicate")
    return reducer(x, 2)[0, 0].cpu().numpy()


def band_quality(raw, gate, source_band, quality, masks):
    raw2, used2 = raw.square(), (raw * gate).square()
    raw_map, used_map = as_map(raw), as_map(raw * gate)
    ref = as_map(source_band)
    weight = raw2.sum(dim=1)[0].cpu().numpy()
    weighted = (raw2 * gate).sum(dim=1)[0].cpu().numpy()
    gate_map = gate.mean(dim=1)[0].cpu().numpy()
    for region, mask in masks.items():
        tmask = torch.as_tensor(mask, device=raw.device)
        e0, e1 = raw2[..., tmask].sum().item(), used2[..., tmask].sum().item()
        yield dict(region=region, pixels=int(mask.sum()), raw_energy=e0, gated_energy=e1,
                   retention=divide(e1, e0), weighted_gate=divide(weighted[mask].sum(), weight[mask].sum()),
                   gate_quality_pearson=corr(gate_map[mask], quality[mask]),
                   raw_source_band_pearson=corr(raw_map[mask], ref[mask]),
                   gated_source_band_pearson=corr(used_map[mask], ref[mask]),
                   source_band_gradient_direction=direction_similarity(
                       gradient(used_map, .7), gradient(ref, .7), mask))


def fuse(models, optical, parts):
    bo, do, bs, ds = parts
    bi, di = bo + bs, do + ds
    bf, df = models["base_fuse"](bi), models["detail_fuse"](di)
    output, reduced = models["decoder"](optical, bf, df)
    return output, dict(base_fuse_input=bi, base_fuse_output=bf, detail_fuse_input=di,
                        detail_fuse_output=df, decoder_concat=torch.cat((bf, df), dim=1),
                        decoder_reduced=reduced, output=output)


def diagnostic_scene(models, arm, optical, sar, ycrcb, scene, cached, preview):
    encoder = models["encoder"]
    sources = [encoder.encoder_level1(encoder.patch_embed(image)) for image in (optical, sar)]
    optical_u8, sar_u8 = quantize(optical), quantize(sar)
    references, masks = source_regions(optical_u8, sar_u8)
    tables = {name: [] for name in ("decomposition_quality", "subband_quality", "gate_analysis",
                                    "region_analysis", "fusion_interface", "counterfactual")}
    if arm == "lwpd":
        wavelet = encoder.lwpd
        if wavelet.mode != "gated" or not isinstance(wavelet.haar, HaarDWT2D):
            raise ValueError("Expected the original gated Haar LWPD-E2")
        parts, original = wavelet(*sources, sar_image=sar, return_diagnostics=True)
    else:
        parts = tuple(tensor for source in sources for tensor in
                      (encoder.baseFeature(source), encoder.detailFeature(source)))
    valid = masks["valid"]
    preview_maps = {"optical": optical_u8, "sar": sar_u8}
    for name, tensors in (("encoder", sources), ("base", parts[::2]), ("detail", parts[1::2])):
        maps = [as_map(tensor) for tensor in tensors]
        tables["decomposition_quality"].append(dict(node=name, **pair_quality(*tensors, maps, valid)))
        for modality, tensor, array, reference, source in zip(MODALITIES, tensors, maps, references, sources):
            energy_fraction = divide(tensor.square().sum().item(), source.square().sum().item())
            tables["region_analysis"].extend(dict(input_normalized_energy=energy_fraction, **r)
                                             for r in region_rows(name, modality, array, reference, masks))
            preview_maps[f"{modality}_{name}"] = norm_map(array, valid).astype(np.uint8)
    baseline, nodes = fuse(models, optical, parts)
    maps = {name: as_map(value) for name, value in nodes.items()}
    for name, tensor in nodes.items():
        previous = {"base_fuse_output": "base_fuse_input", "detail_fuse_output": "detail_fuse_input",
                    "decoder_reduced": "decoder_concat", "output": "decoder_reduced"}.get(name)
        tables["fusion_interface"].append(dict(
            node=name, **interface_stats(tensor),
            previous_spatial_pearson=corr(maps[name][valid], maps[previous][valid]) if previous else None,
        ))
        for modality, reference in zip(MODALITIES, references):
            tables["region_analysis"].extend(region_rows(name, modality, maps[name], reference, masks))

    if preview is not None:
        preview.mkdir(parents=True)
        preview_maps.update({f"region_{name}": mask.astype(np.uint8) * 255 for name, mask in masks.items()})
        preview_maps.update({f"{name}_structure_proxy": norm_map(ref[1], valid).astype(np.uint8)
                             for name, ref in zip(MODALITIES, references)})
        for name, array in preview_maps.items():
            Image.fromarray(array).save(preview / f"{name}.png")
    edge = edge_regions(None, optical_u8, sar_u8)

    def record(case, image, changed_parts, changed_nodes):
        native = quantize(image)
        bgr, scoring_y = compose_rgb_y(native, ycrcb)
        prior = cached.get((scene, CACHE_CASES.get(case))) if arm == "lwpd" else None
        row = dict(case=case, **prior) if prior is not None else score_row(case, scoring_y, optical_u8, sar_u8, edge)
        delta = image - baseline
        row.update(output_delta_rms=delta.square().mean().sqrt().item(), output_mean_delta=delta.mean().item())
        for name, before, after in zip(("optical_base", "optical_detail", "sar_base", "sar_detail"),
                                       parts, changed_parts):
            row[f"{name}_delta_rms"] = (after - before).square().mean().sqrt().item()
        for name in ("base_fuse_output", "detail_fuse_output", "decoder_reduced"):
            row[f"{name}_delta_rms"] = (changed_nodes[name] - nodes[name]).square().mean().sqrt().item()
        tables["counterfactual"].append(row)
        if preview is not None:
            Image.fromarray(bgr[:, :, ::-1]).save(preview / f"{case}_rgb.png")

    record("E0", baseline, parts, nodes)
    if arm == "control":
        return tables

    haar = wavelet.haar
    bands = [haar(source)[0] for source in sources]
    image_bands = [haar(source)[0] for source in (optical, sar)]
    size = optical.shape[-2:]
    contexts = [torch.cat(group, dim=1) for group in bands]
    logits = [
        (wavelet.optical_self_gate(contexts[0]), wavelet.optical_cross_gate(torch.cat(contexts, 1))),
        (wavelet.sar_self_gate(contexts[1]), wavelet.sar_cross_gate(torch.cat(contexts[::-1], 1))),
    ]

    def activate(logit):
        return (wavelet.gate_floor + (1 - wavelet.gate_floor) * logit.sigmoid()).chunk(3, dim=1)

    gates = [activate(own + cross) for own, cross in logits]
    for chosen, name in zip(gates, ("optical_gates", "sar_coefficients")):
        torch.testing.assert_close(torch.stack(chosen, 2), original[name])
    zeros = [torch.zeros_like(group[0]) for group in bands]
    raw_base = [haar.inverse((group[0], z, z, z), size) for group, z in zip(bands, zeros)]
    raw_detail = [haar.inverse((z, *group[1:]), size) for group, z in zip(bands, zeros)]
    band_valid = crop_pool(valid, optical.device, F.avg_pool2d) == 1
    projected = {name: (crop_pool(mask, optical.device, F.max_pool2d) > 0) & band_valid
                 for name, mask in masks.items()}
    qualities = [crop_pool(ref[1], optical.device, F.avg_pool2d) for ref in references]
    for case in ("E0", *GATES):
        chosen = list(gates)
        if case in GATES:
            affected, component = GATES[case]
            chosen[affected] = activate(logits[affected][0 if component == "self" else 1])
        for index, modality in enumerate(MODALITIES):
            for direction, raw, gate, ref in zip(DIRECTIONS, bands[index][1:], chosen[index], image_bands[index][1:]):
                tables["gate_analysis"].append(dict(case=case, modality=modality, direction=direction,
                                                   **tensor_distribution(gate)))
                tables["subband_quality"].extend(
                    dict(case=case, modality=modality, direction=direction, **row)
                    for row in band_quality(raw, gate, ref, qualities[index], projected))
        if case in GATES:
            changed = list(parts)
            changed[2 * affected + 1] = haar.inverse(
                (zeros[affected], *(band * g for band, g in zip(bands[affected][1:], chosen[affected]))), size)
            image, changed_nodes = fuse(models, optical, changed)
            record(case, image, changed, changed_nodes)
    for case, (update_base, update_detail) in BRANCHES.items():
        changed = tuple(value for i in range(2) for value in (
            raw_base[i] if update_base else parts[2*i], raw_detail[i] if update_detail else parts[2*i+1]))
        image, changed_nodes = fuse(models, optical, changed)
        record(case, image, changed, changed_nodes)
    return tables


def existing_scores(checkpoint, split_hash, ids):
    if not CACHE.is_dir():
        return {}, None
    meta = read_json(CACHE / "diagnosis.json")
    if (meta["checkpoint_sha256"], meta["split_manifest_sha256"], meta["scene_ids"],
        meta["metric_profile"], meta["scoring_input"]) != (
        checkpoint, split_hash, ids, "paper", "saved_rgb_uint8_then_y"
    ):
        raise ValueError("Prior formal gate diagnostic does not match this run")
    path = CACHE / "fusion.csv"
    scores = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            scene, case = row.pop("scene_id"), row.pop("case")
            if case in CACHE_CASES.values():
                scores[scene, case] = {key: float(value) if value else None for key, value in row.items()}
    if set(scores) != {(scene, case) for scene in ids for case in CACHE_CASES.values()}:
        raise ValueError("Incomplete reusable gate diagnostics")
    return scores, dict(path=path.as_posix(), sha256=sha256_file(path))


def report(path, ids, tables, cache):
    lines = ["# 原始 LWPD-E2 分解机制诊断", "",
             f"正式 train8000 的配对检查点，共 {len(ids)} 景固定 val64。终图按 paper RGB→Y 评分。",
             "结构参考独立于模型，由两尺度梯度、局部方向连贯性与跨尺度方向一致性构成。"
             "共有区还要求两源方向一致，单模态区表示只有一源达到结构阈值。"
             "低连贯高梯度区域只作为不确定纹理代理，不能标记为噪声。"
             "Haar 区域按 2×2 支撑投影，不同区域可在同一单元相交。", "",
             "Base 旁路使用未调制 LL，Detail 旁路使用未门控高频。两种旁路均取自同一检查点、同一编码张量。"
             "它们检验低频调制与高频门控在冻结后端中的作用，不能等同于原版 CDDFuse 的学习式分解。",
             "E1/E2 为仅保留光学/SAR Self，E3/E4 为仅保留光学/SAR Cross。"
             "Cross 同时读取两源，整支消融无法区分其中某一输入的独立贡献。", "",
             "| 模型/节点 | 区域 | 空间相关 | 梯度方向 | 边缘 IoU | 空间 MS-SSIM |",
             "| --- | --- | ---: | ---: | ---: | ---: |"]
    def cell(values):
        d = distribution([v for v in values if v is not None])
        return "—" if not d["n"] else f'{d["mean"]:.5g} ({d["n"]})'
    for key, metrics in grouped_summary(tables["decomposition_quality"], ("arm", "node")).items():
        entries = [f'{metrics[m]["mean"]:.5g} ({metrics[m]["n"]})' if metrics[m]["n"] else "—"
                   for m in ("spatial_rms_pearson", "gradient_direction", "edge_iou", "spatial_ms_ssim")]
        lines.append("| " + " | ".join((key, "有效区", *entries)) + " |")
    lines.extend(("", "## E0 方向子带与结构代理", "",
                  "| 模态/方向 | 全有效区保留率 | 共有区保留率 | 本模态独有区保留率 | 不确定纹理区保留率 | 门控与结构代理相关 |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"))
    baseline_bands = [r for r in tables["subband_quality"] if r["case"] == "E0"]
    for modality in MODALITIES:
        for direction in DIRECTIONS:
            rows = [r for r in baseline_bands if r["modality"] == modality and r["direction"] == direction]
            rates = [cell([r["retention"] for r in rows if r["region"] == where])
                     for where in ("valid", "shared", f"{modality}_only", "uncertain_texture")]
            quality = cell([r["gate_quality_pearson"] for r in rows if r["region"] == "valid"])
            lines.append("| " + " | ".join((f"{modality}/{direction}", *rates, quality)) + " |")
    lines.extend(("", "## 冻结融合接口", "",
                  "| 模型/节点 | RMS | 有效通道比例 | 与上一节点的空间 RMS 相关 |",
                  "| --- | ---: | ---: | ---: |"))
    for key, metrics in grouped_summary(tables["fusion_interface"], ("arm", "node")).items():
        entries = [f'{metrics[m]["mean"]:.5g} ({metrics[m]["n"]})' if metrics[m]["n"] else "—"
                   for m in ("rms", "effective_channel_fraction", "previous_spatial_pearson")]
        lines.append("| " + " | ".join((key, *entries)) + " |")
    keys = ("FMI", "Nabf", "Qabf", "VIF", "optical_strong_edge_quality", "sar_strong_edge_quality")
    lines.extend(("", "## 同模型反事实相对 E0 的配对平均差值", "",
                  "| 条件 | " + " | ".join(keys) + " |",
                  "| --- |" + " ---: |" * len(keys)))
    for case in CASES[1:]:
        rows = [r for r in tables["counterfactual_deltas"] if r["case"] == case]
        lines.append("| " + " | ".join((case, *(cell([r[k] for r in rows]) for k in keys))) + " |")
    if cache:
        lines.extend(("", "E0、E1 与 E3 的已有 RGB→Y 终图指标复用上轮正式档案。"
                          "本轮仍在同一模型内记录实际分解、门控和输出变化。"))
    lines.extend(("", "报告中括号为有效景数。假设判断应分别核对 Base 的共有结构对应、"
                      "Detail 的本模态结构富集与不确定纹理占比、各区域门控选择性，以及旁路后的终图配对变化。", ""))
    path.write_text("\n".join(lines), encoding="utf-8")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cuda"], default="cuda")
    parser.add_argument("--metric-profile", choices=["paper"], default="paper")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--scene-id", help="Single-scene smoke test")
    parser.add_argument("--preview-scene-ids", nargs="+", default=[])
    args = parser.parse_args()
    main_table = read_json(FORMAL_ARCHIVE)
    fixed = read_json(OUTPUT / "run_metadata.json")
    ids = fixed["scene_ids"]
    manifest_hash = sha256_file(MANIFEST)
    train_hash = sha256_file(TRAIN8000_MANIFEST)
    splits, _ = manifest_pairs(DATA, MANIFEST)
    by_id = {pair[0].stem: pair for pair in splits["val"]}
    if (len(ids) != 64 or ids != list(by_id) or manifest_hash != fixed["split_manifest_sha256"]
        or main_table["split_manifest_sha256"] != train_hash or main_table["metric_profile"] != "paper"
        or main_table["output_policy"] != "saved_rgb_uint8_then_y"
        or not set(ids) <= set(read_json(TRAIN8000_MANIFEST)["splits"]["val"])):
        raise ValueError("Expected the formal train8000 archives and fixed held-out val64")
    checkpoints = main_table["checkpoints"]
    for arm in ("control", "lwpd"):
        record = checkpoints[arm]
        if sha256_file(Path(record["checkpoint"])) != record["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint mismatch: {arm}")
    cache, cache_record = existing_scores(checkpoints["lwpd"]["checkpoint_sha256"], manifest_hash, ids)
    if args.scene_id:
        ids = [args.scene_id]
        # The smoke test also validates independent scores.
        cache, cache_record = {}, None
    if not set(args.preview_scene_ids) <= set(ids) or not set(ids) <= set(by_id):
        parser.error("Selected scenes must be in this run and belong to val64")
    work = pending(args.output_dir)
    device = cuda_device(args.device)
    tables = {}
    for arm in ("control", "lwpd"):
        with torch.serialization.safe_globals([WindowsPath]):
            models, _ = load_variant_models(Path(checkpoints[arm]["checkpoint"]), args.device, requested=VARIANTS[arm])
        for i, scene in enumerate(ids, 1):
            _, _, ycrcb, (optical, sar) = source_pair(by_id[scene], device)
            preview = work / "visualizations" / scene / arm if scene in args.preview_scene_ids else None
            for name, rows in diagnostic_scene(models, arm, optical, sar, ycrcb, scene, cache, preview).items():
                tables.setdefault(name, []).extend(dict(arm=arm, scene_id=scene, **row) for row in rows)
            if i == 1 or i % 8 == 0 or i == len(ids):
                print(f"{arm}: {i}/{len(ids)}", flush=True)
        del models
    tables["counterfactual_deltas"] = paired_deltas([
        {key: value for key, value in row.items() if key != "arm"}
        for row in tables["counterfactual"] if row["arm"] == "lwpd"
    ], CASES)
    for name, rows in tables.items():
        write_csv(work / f"{name}.csv", rows)
    report(work / "diagnosis.md", ids, tables, cache_record)
    write_json(work / "run_metadata.json", dict(
        dataset="QXS-SAROPT", split="val64", scene_ids=ids, checkpoints=checkpoints,
        val_manifest=MANIFEST.as_posix(), val_manifest_sha256=manifest_hash,
        training_manifest=TRAIN8000_MANIFEST.as_posix(), training_manifest_sha256=train_hash,
        metric_profile="paper", output_policy="saved_rgb_uint8_then_y", precision="fp32_no_tf32",
        reused_scores=cache_record, device=device_identity(device), cases=list(CASES),
        structure_reference=dict(gradient_sigmas=[.7, 1.6], tensor_sigma=1.5, edge_quantile=.9,
                                 coherence_min=.5, shared_direction_abs_cosine_min=.8,
                                 sar_nonzero_support=11),
        preview_scene_ids=args.preview_scene_ids, script_sha256=sha256_file(Path(__file__)),
    ))
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    work.rename(args.output_dir)
    print(args.output_dir)


if __name__ == "__main__":
    main()
