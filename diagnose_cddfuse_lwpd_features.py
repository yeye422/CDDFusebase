"""Frozen feature diagnostics for the matched CDDFuse/LWPD-E2 val64 pair."""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path, WindowsPath
from statistics import fmean, pstdev

import cv2
import numpy as np
from PIL import Image
import torch

from lwpd import HaarDWT2D
from cddfuse_lwpd_encoder import LWPD_REPLACEMENT_VARIANT
from run_cddfuse_lwpd_ablation import DATA, MANIFEST, OUTPUT, final_checkpoint
from run_dcfd_frozen import device_identity, quantize, source_pair
from run_e2_iccr_validation import cuda_device
from run_e2_mcrl_pilot import pending
from run_qxs_reference_test1000 import read_json, write_json
from test_OS import load_variant_models
from train_direct_fusion import sha256_file
from utils.dataset_os import manifest_pairs
from utils.fusion_metrics import DEFAULT_PROFILE, FusionEvaluator


DIRECTIONS = ("LH", "HL", "HH")
MODALITIES = ("optical", "sar")
VARIANTS = {"control": "original", "lwpd": LWPD_REPLACEMENT_VARIANT}
EPS = 1e-12
GATE_STEP = 0.10
EDGE_QUANTILE = 0.90
GATE_CASES = ("unchanged", *MODALITIES)
FUSION_METRICS = ("PSNR", "Qabf", "Nabf", "SSIM", "FMI")
OUTPUT_ROOT = Path("test_result/cddfuse_lwpd_feature_diagnosis_v1")


def ratio(numerator, denominator):
    return numerator / denominator if denominator > EPS else None


def stats(feature):
    mean, std, energy, l1 = torch.stack((
        feature.mean(), feature.std(correction=0), feature.square().sum(), feature.abs().sum(),
    )).tolist()
    if not all(map(math.isfinite, (mean, std, energy, l1))):
        raise FloatingPointError("Non-finite feature statistics")
    return dict(mean=mean, std=std, rms=math.sqrt(energy / feature.numel()),
                energy=energy, l1=l1, l2=math.sqrt(energy))


def cosine(a, b):
    a, b = a.flatten(), b.flatten()
    dot, norm_a, norm_b = torch.stack((
        torch.dot(a, b), torch.linalg.vector_norm(a), torch.linalg.vector_norm(b),
    )).tolist()
    return ratio(dot, norm_a * norm_b)


def comparison(a, b):
    return dict(cosine=cosine(a, b), pearson=cosine(a - a.mean(), b - b.mean()))


def relative_error(reference, value):
    error, norm = torch.stack((
        torch.linalg.vector_norm(reference - value), torch.linalg.vector_norm(reference),
    )).tolist()
    return ratio(error, norm)


def spatial_rms(tensor):
    return tensor.square().mean(dim=1).sqrt()


def interface_stats(tensor):
    values = stats(tensor)
    channels = tensor.square().sum(dim=(0, 2, 3))
    shares = channels / channels.sum().clamp_min(EPS)
    values.update(channels=tensor.shape[1],
                  top_channel_energy_share=shares.max().item() if values["energy"] > EPS else None,
                  effective_channel_fraction=ratio(1., shares.square().sum().item() * len(shares)))
    return values


def gate_stats(band, gate, coefficient):
    pixels = band.square()
    raw, gated, weighted, mean, effective = torch.stack((
        pixels.sum(), (band * coefficient).square().sum(), (pixels * gate).sum(),
        gate.mean(), coefficient.mean(),
    )).tolist()
    return dict(raw_energy=raw, gated_energy=gated, gate_mean=mean, effective_gate_mean=effective,
                weighted_gate_mean=ratio(weighted, raw), energy_retention=ratio(gated, raw))


def save_map(directory, name, values, scale=1.):
    pixels = np.rint((values / max(scale, EPS)).clamp(0, 1).cpu().numpy() * 255)
    Image.fromarray(pixels.astype(np.uint8)).save(directory / f"{name}.png")


def edge_regions(directory, optical, sar):
    valid = cv2.erode((sar > 0).astype(np.uint8), np.ones((3, 3), np.uint8),
                      borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    regions = {}
    for modality, source in zip(MODALITIES, (optical, sar)):
        magnitude, angle = FusionEvaluator.Qabf_getArray(source.astype(float))
        supported = valid & (magnitude > 0)
        mask = supported.copy()
        if supported.any():
            mask &= magnitude >= np.quantile(magnitude[supported], EDGE_QUANTILE)
        if directory is not None:
            Image.fromarray(mask.astype(np.uint8) * 255).save(directory / f"{modality}_strong_edges.png")
        regions[modality] = (magnitude, angle, mask)
    return regions


def strong_edge_scores(image, regions):
    values = {}
    out_magnitude, out_angle = FusionEvaluator.Qabf_getArray(image.astype(float))
    for modality, (magnitude, angle, mask) in regions.items():
        values[f"{modality}_strong_edge_pixels"] = int(mask.sum())
        quality = FusionEvaluator.Qabf_getQabf(angle, magnitude, out_angle, out_magnitude)
        values[f"{modality}_strong_edge_quality"] = float(quality[mask].mean()) if mask.any() else None
    return {name: value if value is not None and math.isfinite(value) else None
            for name, value in values.items()}


def output_scores(image, optical, sar, regions):
    values = {name: float(getattr(FusionEvaluator, name)(image, optical, sar))
              for name in FUSION_METRICS}
    scores = {name: value if math.isfinite(value) else None for name, value in values.items()}
    scores.update(strong_edge_scores(image, regions))
    return scores


def preview(directory, arm, models, optical, sar, source_features, parts, haar, fused, base,
            wavelets, gates):
    directory.mkdir(parents=True)
    save_map(directory, "optical_y", optical[0, 0])
    save_map(directory, "sar", sar[0, 0])
    save_map(directory, "fused", fused[0, 0])
    save_map(directory, "sar_zero_mask", (sar[0, 0] == 0).float())
    for kind, tensors in (("input", source_features), ("base", parts[::2]), ("detail", parts[1::2])):
        maps = [spatial_rms(tensor)[0] for tensor in tensors]
        scale = max(value.max().item() for value in maps)
        for modality, value in zip(MODALITIES, maps):
            save_map(directory, f"{modality}_{kind}_rms", value, scale)
    if arm == "control":
        return [], []

    ll_maps = [spatial_rms(bands[0])[0] for bands, _ in wavelets]
    ll_scale = max(value.max().item() for value in ll_maps)
    for modality, value in zip(MODALITIES, ll_maps):
        save_map(directory, f"{modality}_LL_raw_rms", value, ll_scale)
    for index, direction in enumerate(DIRECTIONS):
        raw_maps = [spatial_rms(bands[index + 1])[0] for bands, _ in wavelets]
        gated_maps = [spatial_rms(bands[index + 1] * gate[1][index])[0]
                      for (bands, _), gate in zip(wavelets, gates)]
        scale = max(value.max().item() for value in raw_maps)
        for modality, raw, gated, (gate, _) in zip(MODALITIES, raw_maps, gated_maps, gates):
            save_map(directory, f"{modality}_{direction}_raw_rms", raw, scale)
            save_map(directory, f"{modality}_{direction}_gated_rms", gated, scale)
            save_map(directory, f"{modality}_{direction}_gate_mean", gate[index].mean(dim=1)[0])

    rows = []
    deltas = []
    optical_u8, sar_u8 = quantize(optical), quantize(sar)
    baseline = quantize(fused)
    regions = edge_regions(directory, optical_u8, sar_u8)
    scores = [dict(case="unchanged", **output_scores(baseline, optical_u8, sar_u8, regions))]
    for index, modality in enumerate(MODALITIES):
        bands, size = wavelets[index]
        _, coefficients = gates[index]
        # Add only the IDWT contribution of the gate change.
        delta_detail = haar.inverse((torch.zeros_like(bands[0]), *(
            GATE_STEP * (1. - coefficient) * band
            for coefficient, band in zip(coefficients, bands[1:])
        )), size)
        detail = models["detail_fuse"](parts[1] + parts[3] + delta_detail)
        changed, _ = models["decoder"](optical, base, detail)
        delta = changed - fused
        changed_u8 = quantize(changed)
        scores.append(dict(case=modality, **output_scores(changed_u8, optical_u8, sar_u8, regions)))
        deltas.append(delta[0, 0].abs())
        rows.append(dict(modality=modality, gate_step=GATE_STEP, mean_delta=delta.mean().item(),
                         mae=delta.abs().mean().item(), rms=delta.square().mean().sqrt().item(),
                         max_abs=delta.abs().max().item(),
                         detail_dose_rms=delta_detail.square().mean().sqrt().item(),
                         uint8_changed_fraction=float(np.mean(changed_u8 != baseline))))
        save_map(directory, f"fused_{modality}_gate_relaxed", changed[0, 0])
    scale = max(value.max().item() for value in deltas)
    for modality, value in zip(MODALITIES, deltas):
        save_map(directory, f"delta_abs_{modality}", value, scale)
    return rows, scores


def diagnose(arm, models, optical, sar, directory):
    encoder = models["encoder"]
    if arm == "lwpd":
        sources = tuple(encoder.encoder_level1(encoder.patch_embed(image)) for image in (optical, sar))
        parts, diagnostics = encoder.lwpd(*sources, sar_image=sar, return_diagnostics=True)
        haar = encoder.lwpd.haar
        if encoder.lwpd.mode != "gated" or not isinstance(haar, HaarDWT2D):
            raise ValueError("This diagnostic requires the gated Haar replacement")
        optical_gate = diagnostics["optical_gates"].unbind(dim=2)
        gates = ((optical_gate, optical_gate),
                 (diagnostics["sar_gates"].unbind(dim=2), diagnostics["sar_coefficients"].unbind(dim=2)))
        wavelets = [haar(tensor) for tensor in sources]
    else:
        bo, do, fo = encoder(optical)
        bs, ds, fs = encoder(sar)
        parts, sources = (bo, do, bs, ds), (fo, fs)
        haar, gates, wavelets = None, (), ()

    source_stats = [stats(tensor) for tensor in sources]
    source_similarity = comparison(*sources)
    input_rows = [dict(modality=modality, **values, **source_similarity,
                       optical_sar_rms_ratio=ratio(source_stats[0]["rms"], source_stats[1]["rms"]))
                  for modality, values in zip(MODALITIES, source_stats)]
    subband_rows = []
    for modality, (bands, _), (gate, coefficients) in zip(MODALITIES, wavelets, gates):
        subband_rows.append(dict(modality=modality, direction="LL", raw_energy=stats(bands[0])["energy"]))
        for direction, band, g, coef in zip(DIRECTIONS, bands[1:], gate, coefficients):
            subband_rows.append(dict(modality=modality, direction=direction, **gate_stats(band, g, coef)))
        rows = subband_rows[-3:]
        raw, gated = (sum(row[key] for row in rows) for key in ("raw_energy", "gated_energy"))
        weighted = sum((row["weighted_gate_mean"] or 0.) * row["raw_energy"] for row in rows)
        subband_rows.append(dict(modality=modality, direction="HF_total", raw_energy=raw,
                                 gated_energy=gated, energy_retention=ratio(gated, raw),
                                 gate_mean=fmean(row["gate_mean"] for row in rows),
                                 effective_gate_mean=fmean(row["effective_gate_mean"] for row in rows),
                                 weighted_gate_mean=ratio(weighted, raw)))

    cross = {"Base": comparison(*parts[::2]), "Detail": comparison(*parts[1::2])}
    part_rows = []
    for index, (modality, source) in enumerate(zip(MODALITIES, sources)):
        base, detail = parts[2 * index:2 * index + 2]
        base_stats, detail_stats = stats(base), stats(detail)
        inverse = relative_error(source, haar.inverse(*wavelets[index])) if haar is not None else None
        additive_error = relative_error(source, base + detail)
        for name, values in (("Base", base_stats), ("Detail", detail_stats)):
            part_rows.append(dict(modality=modality, branch=name, **values, **cross[name],
                                  detail_base_rms_ratio=ratio(detail_stats["rms"], base_stats["rms"]),
                                  additive_relative_error=additive_error,
                                  haar_inverse_relative_error=inverse))

    bo, do, bs, ds = parts
    base_in, detail_in = bo + bs, do + ds
    base, detail = models["base_fuse"](base_in), models["detail_fuse"](detail_in)
    interface = []
    for branch, left, right, before, after in (
        ("Base", bo, bs, base_in, base), ("Detail", do, ds, detail_in, detail),
    ):
        before_stats, after_stats = interface_stats(before), interface_stats(after)
        interface.extend((
            dict(position=f"{branch}Fuse_input", **before_stats,
                 source_sum_l2_ratio=ratio(before_stats["l2"], stats(left)["l2"] + stats(right)["l2"])),
            dict(position=f"{branch}Fuse_output", **after_stats,
                 output_input_rms_ratio=ratio(after_stats["rms"], before_stats["rms"]),
                 spatial_rms_pearson=comparison(spatial_rms(before), spatial_rms(after))["pearson"]),
        ))
    interface.append(dict(position="Decoder_concat", **interface_stats(torch.cat((base, detail), dim=1))))
    fused, reduced = models["decoder"](optical, base, detail)
    interface.append(dict(position="Decoder_reduce_channel", **interface_stats(reduced)))
    interventions, scores = preview(
        directory, arm, models, optical, sar, sources, parts, haar, fused, base, wavelets, gates,
    ) if directory is not None else ([], [])
    return dict(input_features=input_rows, subband_gates=subband_rows, base_detail=part_rows,
                fusion_interface=interface, gate_intervention=interventions, intervention_scores=scores)


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, dimensions):
    groups = defaultdict(dict)
    for row in rows:
        group = "/".join(row[key] for key in dimensions)
        for name, value in row.items():
            if isinstance(value, (int, float)) and math.isfinite(value):
                groups[group].setdefault(name, {})[(row["arm"], row["scene_id"])] = value

    def aggregate(values):
        return dict(n=len(values), mean=fmean(values), std=pstdev(values),
                    min=min(values), max=max(values))

    summary = {}
    for group, metrics in groups.items():
        summary[group] = {}
        for name, values in metrics.items():
            control = {scene for arm, scene in values if arm == "control"}
            lwpd = {scene for arm, scene in values if arm == "lwpd"}
            paired = sorted(control & lwpd)
            summary[group][name] = result = {}
            if paired:
                result["lwpd_minus_control"] = aggregate([
                    values["lwpd", scene] - values["control", scene] for scene in paired
                ])
            for arm, scene_ids in (("control", control), ("lwpd", lwpd)):
                if scene_ids:
                    selected = paired if control and lwpd else sorted(scene_ids)
                    if selected:
                        result[arm] = aggregate([values[arm, scene] for scene in selected])
    return summary


def summarize_interventions(rows):
    metrics = (*FUSION_METRICS, *(f"{modality}_strong_edge_quality" for modality in MODALITIES))
    scenes = defaultdict(dict)
    for row in rows:
        scenes[row["scene_id"]][row["case"]] = row
    summary = {}
    deltas = []
    for scene, cases in scenes.items():
        for case in MODALITIES:
            row = dict(scene_id=scene, case=case)
            for name in metrics:
                values = [cases[key][name] for key in GATE_CASES]
                row[name] = cases[case][name] - values[0] if None not in values else None
            deltas.append(row)
    for case in MODALITIES:
        summary[case] = {}
        for name in metrics:
            selected = [row for row in deltas if row["case"] == case and row[name] is not None]
            values = [row[name] for row in selected]
            summary[case][name] = dict(
                n=len(values), baseline_mean=fmean(scenes[row["scene_id"]]["unchanged"][name]
                                                for row in selected) if values else None,
                delta_mean=fmean(values) if values else None,
                delta_std=pstdev(values) if values else None,
                increased=sum(value > 0 for value in values), decreased=sum(value < 0 for value in values),
            )
    return summary if rows else {}, deltas


def write_report(path, summary, ids, gate_summary):
    lines = [
        "# LWPD-E2 特征分解诊断", "",
        f"QXS-SAROPT 固定 val64 中的 {len(ids)} 景，配对使用两组第 16 轮权重。"
        "数值为逐景均值 ± 总体标准差，括号内为有效景数。", "",
        "| 位置 | 指标 | CDDFuse | LWPD-E2 | 配对差值（E2 − CDDFuse） |",
        "| --- | --- | ---: | ---: | ---: |",
    ]

    def cell(entry):
        return "—" if entry is None else f'{entry["mean"]:.5g} ± {entry["std"]:.3g} ({entry["n"]})'

    sections = (
        ("input_features", ("optical_sar_rms_ratio", "cosine")),
        ("subband_gates", ("energy_retention",)),
        ("base_detail", ("rms", "pearson", "detail_base_rms_ratio",
                         "additive_relative_error", "haar_inverse_relative_error")),
        ("fusion_interface", ("source_sum_l2_ratio", "output_input_rms_ratio",
                              "effective_channel_fraction", "spatial_rms_pearson")),
        ("gate_intervention", ("mae", "rms")),
    )
    for table, metrics in sections:
        for position, entries in summary[table].items():
            for metric in metrics:
                if metric in entries:
                    entry = entries[metric]
                    cells = [cell(entry.get(arm)) for arm in ("control", "lwpd", "lwpd_minus_control")]
                    lines.append("| " + " | ".join((position, metric, *cells)) + " |")
    lines.extend((
        "", "先对照编码特征的光学/SAR RMS 比，再比较各方向高频能量保留率。"
        "保留率按景计算，HF_total 先汇总该景三个方向的能量。"
        "Base/Detail 的相关性和叠加偏差描述特征组织。原版 CDDFuse 的两支输出没有加性重构约束。",
        "", "DetailFuse 输入的 source_sum_l2_ratio 越小，两个来源叠加时的抵消越明显。"
        "输出/输入 RMS 比、有效通道比例及空间 RMS 图的 Pearson 系数描述融合前后的响应变化。"
        "这些统计无法单独确定语义信息损失。", "",
        "若运行了指定景，门控干预按 G′ = G + 0.1(1 − G) 分别放宽两种模态的高频门控。"
        "差分图对两种干预使用共同尺度，逐景 CSV 保留浮点输出的绝对变化。", "",
    ))
    if gate_summary:
        lines.extend((
            "## 冻结 LWPD-E2 的单模态门控干预", "",
            "整图指标使用仓库统一评测协议。两种强边缘分数分别对各自源图的正梯度取最高约一成，"
            "评估同一位置上融合图的梯度幅值与方向传递质量。"
            "边缘统计只纳入 SAR 的 3×3 邻域均非零的位置，两种源图的边缘掩码允许重叠。"
            "每个指标使用三种输出都有有限值的共同场景。", "",
            "| 指标 | 未干预均值 | 光学门控 Δ | SAR 门控 Δ | 共同景数 |",
            "| --- | ---: | ---: | ---: | ---: |",
        ))
        for name, optical in gate_summary["optical"].items():
            sar = gate_summary["sar"][name]
            if optical["n"]:
                lines.append(f'| {name} | {optical["baseline_mean"]:.6g} | '
                             f'{optical["delta_mean"]:+.6g} | {sar["delta_mean"]:+.6g} | {optical["n"]} |')
            else:
                lines.append(f"| {name} | — | — | — | 0 |")
        lines.extend(("", "Δ 为干预后减去同一景的未干预结果。相同门控步长可产生不同的特征扰动，"
                      "逐景 gate_intervention.csv 同时记录实际注入的 Detail RMS。"
                      "Nabf 的变化反映伪影指标变化，具体结构或斑点需对照源图与差分图。", ""))
    path.write_text("\n".join(lines), encoding="utf-8")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda", choices=["cuda"])
    parser.add_argument("--data-root", type=Path, default=DATA)
    parser.add_argument("--output-dir", type=Path, required=True, help=f"New run directory under {OUTPUT_ROOT}")
    parser.add_argument("--scene-ids", nargs="+", help="Subset of fixed val64 for previews and interventions")
    args = parser.parse_args()
    archive = read_json(OUTPUT / "run_metadata.json")
    manifest_hash = sha256_file(MANIFEST)
    if manifest_hash != archive["split_manifest_sha256"]:
        raise ValueError(f"val64 manifest hash differs from the archived run: {MANIFEST}")
    splits, _ = manifest_pairs(args.data_root, MANIFEST)
    by_id = {pair[0].stem: pair for pair in splits["val"]}
    if len(by_id) != 64 or list(by_id) != archive["scene_ids"]:
        raise ValueError("Expected the archived val64 scene IDs in manifest order")
    ids = args.scene_ids or list(by_id)
    if len(set(ids)) != len(ids) or not set(ids) <= by_id.keys():
        parser.error("--scene-ids must be unique IDs from the fixed val64")
    pairs = [by_id[scene_id] for scene_id in ids]
    checkpoints = {}
    for arm in VARIANTS:
        checkpoint = final_checkpoint(arm)
        digest = sha256_file(checkpoint)
        if digest != archive["checkpoints"][arm]["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint hash differs from the archived run: {checkpoint}")
        checkpoints[arm] = dict(path=checkpoint.as_posix(), sha256=digest, variant=VARIANTS[arm])

    device = cuda_device(args.device)
    work = pending(args.output_dir)
    dimensions = dict(input_features=("modality",), subband_gates=("modality", "direction"),
                      base_detail=("modality", "branch"), fusion_interface=("position",),
                      gate_intervention=("modality",))
    tables = {table: [] for table in dimensions}
    for arm, variant in VARIANTS.items():
        with torch.serialization.safe_globals([WindowsPath]):
            models, _ = load_variant_models(final_checkpoint(arm), args.device, requested=variant)
        for index, (scene_id, pair) in enumerate(zip(ids, pairs), 1):
            _, _, _, (optical, sar) = source_pair(pair, device)
            directory = work / "visualizations" / scene_id / arm if args.scene_ids else None
            for name, rows in diagnose(arm, models, optical, sar, directory).items():
                tables.setdefault(name, []).extend(dict(arm=arm, scene_id=scene_id, **row) for row in rows)
            if index == 1 or index % 16 == 0 or index == len(ids):
                print(f"{arm}: {index}/{len(ids)}", flush=True)
        del models

    score_rows = tables.pop("intervention_scores")
    gate_summary, score_deltas = summarize_interventions(score_rows)
    if score_rows:
        write_csv(work / "intervention_scores.csv", score_rows)
        write_csv(work / "intervention_deltas.csv", score_deltas)
    summary = {}
    for table, rows in tables.items():
        if rows:
            write_csv(work / f"{table}.csv", rows)
        summary[table] = summarize(rows, dimensions[table])
    write_report(work / "diagnosis.md", summary, ids, gate_summary)
    write_json(work / "diagnosis.json", dict(
        dataset="QXS-SAROPT", split="val64", split_manifest=MANIFEST.as_posix(),
        split_manifest_sha256=manifest_hash, checkpoints=checkpoints,
        data_root=args.data_root.resolve().as_posix(), scene_ids=ids,
        source_pairs=[dict(scene_id=scene, optical=o.as_posix(), sar=s.as_posix())
                      for scene, (o, s) in zip(ids, pairs)],
        inference_precision="fp32_no_tf32", inference_size="native", device=device_identity(device),
        preview_scene_ids=args.scene_ids or [], gate_step=GATE_STEP if args.scene_ids else None,
        intervention_metric_profile=DEFAULT_PROFILE if args.scene_ids else None,
        intervention_output_policy="clamp_then_uint8" if args.scene_ids else None,
        strong_edge_quantile=EDGE_QUANTILE if args.scene_ids else None,
        intervention_summary=gate_summary,
        script_sha256=sha256_file(Path(__file__)), summary=summary,
    ))
    if args.output_dir.exists():
        raise FileExistsError(f"Output already exists: {args.output_dir}")
    work.rename(args.output_dir)
    print(args.output_dir, flush=True)


if __name__ == "__main__":
    main()
