"""Frozen LWPD-E2 gate component ablation and gate dose response on QXS val64."""

import argparse
import math
from collections import defaultdict
from pathlib import Path, WindowsPath

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from diagnose_cddfuse_lwpd_features import (
    DATA, DIRECTIONS, MANIFEST, MODALITIES, OUTPUT, VARIANTS, comparison, edge_regions,
    final_checkpoint, ratio, relative_error, spatial_rms, strong_edge_scores, write_csv,
)
from lwpd import HaarDWT2D
from run_dcfd_frozen import device_identity, quantize, source_pair
from run_e2_iccr_validation import cuda_device
from run_e2_mcrl_pilot import pending
from run_qxs_reference_test1000 import MANIFEST as TRAIN8000_MANIFEST, METRICS, read_json, write_json
from test_OS import load_variant_models
from train_direct_fusion import sha256_file
from utils.dataset_os import manifest_pairs
from utils.Evaluator import PaperEvaluator


MECHANISM = ("E0", "self_only", "cross_only")
DOSES = {"E0": (0., 0.), "E1": (.10, 0.), "E2": (.25, 0.), "E3": (.50, 0.),
         "E4": (1., 0.), "E5": (0., .25), "E6": (.25, .25)}
OUTPUT_ROOT = Path("test_result/lwpd_e2_gate_causality_v1")
FORMAL_ARCHIVE = Path("test_result/qxs_cddfuse_lwpd_matched_rgb_paper_test1000_v1/run_metadata.json")
FOCUSED = ("E0", "E2", "E4", "self_only", "cross_only")


def distribution(x):
    x = np.asarray(x, dtype=float)
    if not x.size:
        return dict(n=0, mean=None, median=None, std=None, p10=None, p90=None)
    p10, median, p90 = np.quantile(x, [.1, .5, .9])
    return dict(n=int(x.size), mean=float(x.mean()), median=float(median), std=float(x.std()),
                p10=float(p10), p90=float(p90))


def tensor_distribution(tensor):
    x = tensor.flatten()
    percentiles = torch.quantile(x, x.new_tensor([.1, .5, .9]))
    mean, std, p10, median, p90 = torch.cat((
        torch.stack((x.mean(), x.std(correction=0))), percentiles,
    )).tolist()
    return dict(mean=mean, median=median, std=std, p10=p10, p90=p90)


def haar_regions(mask, valid, reference):
    def pool(array, reducer):
        x = torch.as_tensor(array, device=reference.device, dtype=reference.dtype)[None, None]
        h, w = x.shape[-2:]
        if h % 2 or w % 2:
            x = F.pad(x, (0, w % 2, 0, h % 2), mode="replicate")
        return reducer(x, 2)

    supported = pool(valid, F.avg_pool2d) == 1
    strong = pool(mask, F.max_pool2d) > 0
    return {"strong": supported & strong, "other_valid": supported & ~strong}


def band_row(raw, gate, regions):
    squared = raw.square()
    gated = (raw * gate).square()
    e0, e1, weighted = torch.stack((squared.sum(), gated.sum(), (squared * gate).sum())).tolist()
    row = dict(raw_energy=e0, gated_energy=e1, energy_retention=ratio(e1, e0),
               energy_weighted_gate=ratio(weighted, e0),
               gate_abs_band_pearson=comparison(gate, raw.abs())["pearson"])
    row.update({f"gate_{name}": value for name, value in tensor_distribution(gate).items()})
    for region, mask in regions.items():
        n = int(mask.sum())
        before, after, gate_sum = torch.stack((
            (squared * mask).sum(), (gated * mask).sum(), (gate * mask).sum(),
        )).tolist()
        row.update({f"{region}_cells": n, f"{region}_raw_energy": before,
                    f"{region}_gated_energy": after, f"{region}_retention": ratio(after, before),
                    f"{region}_gate_mean": ratio(gate_sum, n * raw.shape[1])})
    strong, other = row["strong_retention"], row["other_valid_retention"]
    row["strong_minus_other_retention"] = strong - other if strong is not None and other is not None else None
    return row


def decompose(haar, size, bands, gate, base, source, regions):
    raw = torch.stack(bands[1:], dim=2)
    high = raw * gate
    detail = haar.inverse((torch.zeros_like(bands[0]), *high.unbind(2)), size)
    raw_energy, high_energy, source_energy, base_energy, detail_energy = torch.stack((
        raw.square().sum(), high.square().sum(), source.square().sum(),
        base.square().sum(), detail.square().sum(),
    )).tolist()
    response = spatial_rms(detail).flatten()
    sparsity = ratio(math.sqrt(response.numel()) - response.abs().sum().item() /
                     max(torch.linalg.vector_norm(response).item(), 1e-12), math.sqrt(response.numel()) - 1)
    if not response.any():
        sparsity = None
    norms = torch.linalg.vector_norm(raw, dim=2) * torch.linalg.vector_norm(high, dim=2)
    direction = ratio((raw * high).sum().item(), norms.sum().item())
    row = dict(detail_rms=math.sqrt(detail_energy / detail.numel()),
               input_normalized_base_energy=ratio(base_energy, source_energy),
               input_normalized_detail_energy=ratio(detail_energy, source_energy),
               hf_retention=ratio(high_energy, raw_energy), subband_direction_cosine=direction,
               detail_spatial_hoyer=sparsity, additive_relative_error=relative_error(source, base + detail))
    for name, mask in regions.items():
        before = (raw.square() * mask.unsqueeze(2)).sum().item()
        after = (high.square() * mask.unsqueeze(2)).sum().item()
        row[f"{name}_hf_retention"] = ratio(after, before)
    return detail, row


def compose_rgb_y(native_y, optical_ycrcb):
    color = optical_ycrcb.copy()
    color[:, :, 0] = native_y
    bgr = cv2.cvtColor(color, cv2.COLOR_YCrCb2BGR)
    return bgr, cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)[:, :, 0]


def propagation_regions(edge_regions_, valid, reference):
    optical_mag, _, optical = edge_regions_["optical"]
    sar_mag, _, sar = edge_regions_["sar"]
    low = np.zeros_like(valid)
    if valid.any():
        low = ((optical_mag <= np.median(optical_mag[valid])) &
               (sar_mag <= np.median(sar_mag[valid])) & ~(optical | sar))
    return {name: torch.as_tensor(mask, device=reference.device) for name, mask in (
        ("optical_only_edge", optical & ~sar), ("sar_only_edge", sar & ~optical),
        ("shared_edge", optical & sar), ("low_texture", low & valid), ("all", np.ones_like(valid)),
    )}


def perturbation_rows(case, routes, baseline, regions):
    rows = []
    for name, current in routes.items():
        previous = baseline[name]
        delta = current - previous
        for region, mask in regions.items():
            n = int(mask.sum())
            if not n:
                rows.append(dict(case=case, position=name, region=region, pixels=0,
                                 delta_rms=None, baseline_rms=None, relative_rms=None,
                                 output_mean_delta=None, output_grad_delta_rms=None))
                continue
            before = previous[..., mask]
            change = delta[..., mask]
            absolute = change.square().mean().sqrt().item()
            scale = before.square().mean().sqrt().item()
            mean, gradient = None, None
            if name.startswith("decoder_y"):
                mean = change.mean().item()
                # A gradient pair stays inside the region at both endpoints.
                h = delta.diff(dim=-1)[..., mask[:, 1:] & mask[:, :-1]]
                v = delta.diff(dim=-2)[..., mask[1:, :] & mask[:-1, :]]
                energy = ratio((h.square().sum() + v.square().sum()).item(), h.numel() + v.numel())
                gradient = math.sqrt(energy) if energy is not None else None
            rows.append(dict(case=case, position=name, region=region, pixels=n,
                             delta_rms=absolute, baseline_rms=scale, relative_rms=ratio(absolute, scale),
                             output_mean_delta=mean, output_grad_delta_rms=gradient))
    return rows


def evaluate_scene(models, optical, sar, cases, preview, optical_ycrcb=None):
    encoder = models["encoder"]
    lwpd = encoder.lwpd
    haar = lwpd.haar
    if lwpd.mode != "gated" or not isinstance(haar, HaarDWT2D):
        raise ValueError("Expected paired gated Haar LWPD-E2")
    sources = [encoder.encoder_level1(encoder.patch_embed(image)) for image in (optical, sar)]
    parts, diagnostics = lwpd(*sources, sar_image=sar, return_diagnostics=True)
    bases = parts[::2]
    bands = [haar(source)[0] for source in sources]
    size = sources[0].shape[-2:]
    contexts = [torch.cat(group, dim=1) for group in bands]
    self_logits = lwpd.optical_self_gate(contexts[0])
    cross_logits = lwpd.optical_cross_gate(torch.cat(contexts, dim=1))

    def optical_gate(logits):
        effective = lwpd.gate_floor + (1. - lwpd.gate_floor) * logits.sigmoid()
        return torch.stack(effective.chunk(3, dim=1), dim=2)

    original_gates = (diagnostics["optical_gates"], diagnostics["sar_coefficients"])
    torch.testing.assert_close(optical_gate(self_logits + cross_logits), original_gates[0])
    torch.testing.assert_close(diagnostics["sar_gates"], original_gates[1])
    optical_u8, sar_u8 = quantize(optical), quantize(sar)
    if preview is not None:
        preview.mkdir(parents=True)
        for name, source in zip(MODALITIES, (optical_u8, sar_u8)):
            Image.fromarray(source).save(preview / f"{name}.png")
    pixel_regions = edge_regions(preview, optical_u8, sar_u8)
    # Match the image-domain 3x3 support used by edge_regions.
    valid = F.avg_pool2d((sar > 0).float(), 3, stride=1, padding=1)[0, 0].eq(1).cpu().numpy()
    regions = [haar_regions(pixel_regions[name][2], valid, optical) for name in MODALITIES]
    route_regions = propagation_regions(pixel_regions, valid, optical) if optical_ycrcb is not None else None

    tables = {key: [] for key in ("input_bands", "logits", "gate_bands", "decomposition", "fusion")}
    for name, source, base, group in zip(MODALITIES, sources, bases, bands):
        energies = [band.square().sum().item() for band in group]
        total = sum(energies)
        raw_ll = haar.inverse((group[0], *(torch.zeros_like(group[0]),) * 3), size)
        tables["input_bands"].append(dict(
            modality=name, ll_fraction=ratio(energies[0], total), lh_fraction=ratio(energies[1], total),
            hl_fraction=ratio(energies[2], total), hh_fraction=ratio(energies[3], total),
            hf_fraction=ratio(sum(energies[1:]), total),
            haar_inverse_error=relative_error(source, haar.inverse(group, size)),
            base_raw_ll_spatial_pearson=comparison(spatial_rms(base), spatial_rms(raw_ll))["pearson"],
        ))
    for name, logits in (("self", self_logits), ("cross", cross_logits), ("sum", self_logits + cross_logits)):
        for direction, values in zip(DIRECTIONS, logits.chunk(3, dim=1)):
            tables["logits"].append(dict(component=name, direction=direction, **tensor_distribution(values)))

    base_fused = models["base_fuse"](bases[0] + bases[1])
    differences = {}
    for case in cases:
        if case == "self_only":
            gates = optical_gate(self_logits), original_gates[1]
        elif case == "cross_only":
            gates = optical_gate(cross_logits), original_gates[1]
        else:
            gates = tuple(g + alpha * (1. - g) for g, alpha in zip(original_gates, DOSES[case]))
        details = []
        for i, name in enumerate(MODALITIES):
            detail, row = decompose(haar, size, bands[i], gates[i], bases[i], sources[i], regions[i])
            details.append(detail)
            tables["decomposition"].append(dict(case=case, modality=name, **row))
            if case in MECHANISM:
                for direction, raw, gate in zip(DIRECTIONS, bands[i][1:], gates[i].unbind(2)):
                    tables["gate_bands"].append(dict(case=case, modality=name, direction=direction,
                                                      **band_row(raw, gate, regions[i])))
        if case == "E0":
            for actual, expected in zip(details, parts[1::2]):
                torch.testing.assert_close(actual, expected)
        detail_in = details[0] + details[1]
        detail_out = models["detail_fuse"](detail_in)
        fused, decoder_reduced = models["decoder"](optical, base_fused, detail_out)
        native = quantize(fused)
        image = native
        if optical_ycrcb is not None:
            bgr, image = compose_rgb_y(native, optical_ycrcb)
            routes = dict(lwpd_optical_detail=details[0], lwpd_sar_detail=details[1],
                          detail_fuse_input=detail_in, detail_fuse_output=detail_out,
                          decoder_reduced=decoder_reduced, decoder_y_float=fused,
                          decoder_y_native_u8=torch.as_tensor(native, device=fused.device)[None, None].float() / 255,
                          decoder_y_rgb_u8=torch.as_tensor(image.copy(), device=fused.device)[None, None].float() / 255)
            if case == "E0":
                baseline_routes = routes
            tables.setdefault("propagation", []).extend(perturbation_rows(case, routes, baseline_routes, route_regions))
            tables.setdefault("fusion_native", []).append(score_row(case, native, optical_u8, sar_u8, pixel_regions))
        if preview is not None:
            Image.fromarray(image).save(preview / f"{case}_fused.png")
            if optical_ycrcb is not None:
                Image.fromarray(bgr[:, :, ::-1]).save(preview / f"{case}_rgb.png")
                Image.fromarray(native).save(preview / f"{case}_native_y.png")
            floating = fused[0, 0].cpu().numpy()
            if case == "E0":
                baseline = floating
            else:
                differences[case] = np.abs(floating - baseline)
        tables["fusion"].append(score_row(case, image, optical_u8, sar_u8, pixel_regions))
    if differences:
        maximum = max(float(values.max()) for values in differences.values())
        for case, values in differences.items():
            pixels = np.rint(255 * values / max(maximum, 1e-12)).astype(np.uint8)
            Image.fromarray(pixels).save(preview / f"{case}_abs_delta.png")
        write_json(preview / "delta_scale.json", dict(white_float_abs_delta=maximum))
    return tables


def score_row(case, image, optical, sar, regions):
    return dict(case=case, **{
        key: float(value) if math.isfinite(value) else None
        for key, value in zip(METRICS, PaperEvaluator.metric_vector(image, optical, sar))
    }, **strong_edge_scores(image, regions))


def grouped_summary(rows, dimensions):
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        key = "/".join(row[name] for name in dimensions)
        for metric, value in row.items():
            if metric not in (*dimensions, "scene_id"):
                values = groups[key][metric]
                if value is not None and math.isfinite(value):
                    values.append(value)
    return {key: {name: distribution(values) for name, values in metrics.items()}
            for key, metrics in groups.items()}


def paired_deltas(rows, cases, strata=()):
    grouped = defaultdict(dict)
    for row in rows:
        grouped[tuple(row[key] for key in ("scene_id", *strata))][row["case"]] = row
    output = []
    for keys, group in grouped.items():
        metrics = set(group["E0"]) - {"case", "scene_id", *strata}
        comparable = {key for key in metrics if all(group[case][key] is not None for case in cases)}
        for case in cases:
            if case != "E0":
                output.append(dict(zip(("scene_id", *strata), keys), case=case, **{
                    key: group[case][key] - group["E0"][key] if key in comparable else None
                    for key in sorted(metrics)
                }))
    return output


def write_report(path, summary, stage, ids, formal=False):
    lines = ["# LWPD-E2 光学高频门控因果诊断", "",
             f"固定 val64 中的 {len(ids)} 景。实验阶段为 `{stage}`。",
             "所有干预使用同一个冻结检查点。Self-only 和 Cross-only 分别将另一路光学 logit 置零，"
             "沿用门控下限，SAR 门控与两个 Base 分支保持原值。"
             "Cross 分支同时读入光学与 SAR 上下文，消融反映该分支的净作用。", "",
             "强边缘以源图正梯度的 P90 定义，要求 SAR 的 3×3 邻域非零。"
             "Haar 单元只纳入完整有效支撑，只要覆盖一个强边缘像素即归入强边缘组。"
             "分解的方向一致性度量同通道的原始与门控后 LH/HL/HH 向量。", ""]
    specs = [
        ("input_bands", ("hf_fraction", "haar_inverse_error", "base_raw_ll_spatial_pearson")),
        ("decomposition", ("detail_rms", "hf_retention", "strong_hf_retention", "other_valid_hf_retention")),
        ("fusion_deltas", ("PSNR", "SSIM", "Qabf", "Nabf", "FMI",
                           "optical_strong_edge_quality", "sar_strong_edge_quality")),
    ]
    if formal:
        specs.append(("fusion_native_deltas", specs[-1][1]))
        lines.extend(("主评分为 RGB→Y，另保留原生量化 Y。传播统计按单模态强边缘、共有强边缘、"
                      "两源均低纹理和全图输出；delta_rms 是相对同景 E0 的实际扰动幅度。", ""))
    for table, keys in specs:
        lines.extend((f"## {table}", "", "| 分组 | 指标 | 均值 | 中位数 | P10 | P90 | 景数 |",
                      "| --- | --- | ---: | ---: | ---: | ---: | ---: |"))
        for group, metrics in summary[table].items():
            for key in keys:
                stat = metrics[key]
                cells = [f"{stat[name]:.5g}" if stat[name] is not None else "—"
                         for name in ("mean", "median", "p10", "p90")]
                lines.append("| " + " | ".join((group, key, *cells, str(stat["n"]))) + " |")
        lines.append("")
    lines.append("终图采用 paper 口径。配对差值以 E0 为基准，"
                 "每个指标在本阶段各组均有有限值的场景上比较。"
                 "边缘能量和特征方向是结构代理，需与输出边缘质量一起判断。")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("mechanism", "dose", "both", "focused"), required=True)
    parser.add_argument("--model", choices=("pilot", "train8000"), default="pilot")
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--metric-profile", choices=("paper",), default="paper")
    parser.add_argument("--data-root", type=Path, default=DATA)
    parser.add_argument("--output-dir", type=Path, required=True, help=f"New run directory under {OUTPUT_ROOT}")
    parser.add_argument("--scene-id", help="Run one val64 scene for a smoke test")
    parser.add_argument("--preview-scene-ids", nargs="+", default=[], help="Save source, fused, edge and delta images for selected scenes")
    args = parser.parse_args()
    archive = read_json(OUTPUT / "run_metadata.json")
    checkpoint = final_checkpoint("lwpd")
    expected_sha = archive["checkpoints"]["lwpd"]["checkpoint_sha256"]
    formal = args.model == "train8000"
    formal_manifest_hash = None
    if formal:
        main_table = read_json(FORMAL_ARCHIVE)
        model = main_table["checkpoints"]["lwpd"]
        checkpoint, expected_sha = Path(model["checkpoint"]), model["checkpoint_sha256"]
        formal_manifest_hash = sha256_file(TRAIN8000_MANIFEST)
        if (main_table["split_manifest_sha256"] != formal_manifest_hash
                or main_table["metric_profile"] != "paper"
                or main_table["output_policy"] != "saved_rgb_uint8_then_y"):
            raise ValueError("Unexpected train8000 main-table provenance")
        parent_splits = read_json(TRAIN8000_MANIFEST)["splits"]
        if not set(archive["scene_ids"]) <= set(parent_splits["val"]):
            raise ValueError("The fixed val64 must be held out in the train8000 split")
    manifest_hash, checkpoint_hash = sha256_file(MANIFEST), sha256_file(checkpoint)
    if (manifest_hash != archive["split_manifest_sha256"]
            or checkpoint_hash != expected_sha):
        raise ValueError("Expected the archived matched val64 manifest and LWPD-E2 checkpoint")
    splits, _ = manifest_pairs(args.data_root, MANIFEST)
    by_id = {pair[0].stem: pair for pair in splits["val"]}
    if list(by_id) != archive["scene_ids"] or len(by_id) != 64:
        raise ValueError("Expected exactly the fixed val64 scene list")
    if args.scene_id is not None and args.scene_id not in by_id:
        parser.error("--scene-id must belong to the fixed val64")
    ids = [args.scene_id] if args.scene_id else list(by_id)
    if not set(args.preview_scene_ids) <= set(ids):
        parser.error("Preview scene IDs must be included in this run")
    cases = {"mechanism": MECHANISM, "dose": tuple(DOSES),
             "both": (*MECHANISM, *list(DOSES)[1:]), "focused": FOCUSED}[args.stage]
    work = pending(args.output_dir)
    device = cuda_device(args.device)
    with torch.serialization.safe_globals([WindowsPath]):
        models, _ = load_variant_models(checkpoint, args.device, requested=VARIANTS["lwpd"])
    tables = defaultdict(list)
    for i, scene in enumerate(ids, 1):
        _, _, ycrcb, tensors = source_pair(by_id[scene], device)
        preview = work / "visualizations" / scene if scene in args.preview_scene_ids else None
        for name, rows in evaluate_scene(models, *tensors, cases, preview, ycrcb if formal else None).items():
            tables[name].extend(dict(scene_id=scene, **row) for row in rows)
        if i == 1 or i % 8 == 0 or i == len(ids):
            print(f"{i}/{len(ids)}: {scene}", flush=True)
    tables["fusion_deltas"] = paired_deltas(tables["fusion"], cases)
    tables["decomposition_deltas"] = paired_deltas(tables["decomposition"], cases, ("modality",))
    if formal:
        tables["fusion_native_deltas"] = paired_deltas(tables["fusion_native"], cases)
    dimensions = dict(input_bands=("modality",), logits=("component", "direction"),
                      gate_bands=("case", "modality", "direction"), decomposition=("case", "modality"),
                      fusion=("case",), fusion_deltas=("case",), decomposition_deltas=("case", "modality"),
                      fusion_native=("case",), fusion_native_deltas=("case",),
                      propagation=("case", "position", "region"))
    summary = {}
    for name, rows in tables.items():
        write_csv(work / f"{name}.csv", rows)
        summary[name] = grouped_summary(rows, dimensions[name])
    write_report(work / "diagnosis.md", summary, args.stage, ids, formal)
    write_json(work / "diagnosis.json", dict(
        stage=args.stage, model=args.model, dataset="QXS-SAROPT", split="val", scene_ids=ids,
        data_root=args.data_root.resolve().as_posix(), split_manifest=MANIFEST.as_posix(),
        split_manifest_sha256=manifest_hash, checkpoint=checkpoint.as_posix(), checkpoint_sha256=checkpoint_hash,
        cases={case: list(DOSES[case]) if case in DOSES else case for case in cases},
        preview_scene_ids=args.preview_scene_ids,
        metric_profile=args.metric_profile, scoring_input=("saved_rgb_uint8_then_y" if formal else "native_model_Y_clamp_then_uint8"),
        training_split_manifest=TRAIN8000_MANIFEST.as_posix() if formal else None,
        training_split_manifest_sha256=formal_manifest_hash,
        secondary_scoring_input="native_model_Y_clamp_then_uint8" if formal else None,
        precision="fp32_no_tf32", device=device_identity(device),
        script_sha256=sha256_file(Path(__file__)), summary=summary,
    ))
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    work.rename(args.output_dir)
    print(args.output_dir)


if __name__ == "__main__":
    main()
