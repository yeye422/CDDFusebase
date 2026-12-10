"""Batch 1: frozen LWPD-E2 val64 structure attribution and proxy sensitivity."""

import argparse
from collections import defaultdict
from pathlib import Path, WindowsPath

import cv2
import numpy as np
from PIL import Image
import torch

from diagnose_cddfuse_lwpd_features import DATA, DIRECTIONS, MODALITIES, VARIANTS, write_csv
from diagnose_lwpd_e2_mechanism import as_map, crop_pool, direction_similarity, gradient, structure, top_mask
from lwpd import HaarDWT2D
from run_dcfd_frozen import device_identity, quantize, source_pair
from run_e2_iccr_validation import cuda_device
from run_e2_mcrl_pilot import pending
from run_qxs_reference_test1000 import read_json, write_json
from test_OS import load_variant_models
from train_direct_fusion import sha256_file
from utils.dataset_os import manifest_pairs


ARCHIVE = Path("test_result/lwpd_e2_mechanism_diagnosis_v1/train8000_val64_20261211/run_metadata.json")
SETTINGS = {"default": (.90, .80, .50), "edge_p85": (.85, .80, .50), "edge_p95": (.95, .80, .50),
            "direction_070": (.90, .70, .50), "direction_090": (.90, .90, .50),
            "coherence_040": (.90, .80, .40), "coherence_060": (.90, .80, .60)}
REGIONS = ("shared", "optical_only", "sar_only", "uncertain_texture")
SCALES = ((.7, 1), (1.6, 2))
EPS = 1e-12
SEED = 20261212
RESAMPLES = 5000


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator > EPS else None


def valid_support(sar):
    return cv2.erode((sar != 0).astype(np.uint8), np.ones((11, 11), np.uint8),
                     borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)


def region_masks(evidence, valid, setting):
    edge_q, direction_min, coherence_min = setting
    o, s = [top_mask(q, valid, edge_q) & (coherence >= coherence_min)
            for _, q, coherence in evidence]
    (x, y, a), (u, v, b) = [row[0] for row in evidence]
    aligned = np.abs(x*u + y*v) / (a*b + EPS)
    uncertain = np.logical_or.reduce([
        top_mask(g[2], valid, edge_q) & (coherence < coherence_min) for g, _, coherence in evidence
    ]) & ~(o | s)
    weak = (valid & (a <= np.median(a[valid])) & (b <= np.median(b[valid])) & ~(o | s | uncertain)
            if valid.any() else valid.copy())
    return dict(shared=o & s & (aligned >= direction_min), optical_only=o & ~s, sar_only=s & ~o,
                uncertain_texture=uncertain, weak_texture=weak)


def dilate(mask, radius):
    return cv2.dilate(mask.astype(np.uint8), np.ones((2*radius+1, 2*radius+1), np.uint8)).astype(bool)


def edge_evidence(array, valid):
    result = []
    for scale, radius in SCALES:
        grad = gradient(array, scale)
        mask = top_mask(grad[2], valid)
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        connected = mask & (stats[:, cv2.CC_STAT_AREA][labels] >= 8)
        result.append((grad, mask, dilate(mask, radius), dilate(connected, radius)))
    return result


def location_metrics(feature, reference, region):
    recalls, precisions, continuous, directions = [], [], [], []
    for (grad, detected, near, long_near), (src, target, source_near, _) in zip(feature, reference):
        actual = target & region
        predicted = detected & region
        recalls.append(ratio((actual & near).sum(), actual.sum()))
        precisions.append(ratio((predicted & source_near).sum(), predicted.sum()))
        continuous.append(ratio((actual & long_near).sum(), actual.sum()))
        directions.append(direction_similarity(grad, src, actual))
    def average(values):
        finite = [value for value in values if value is not None]
        return float(np.mean(finite)) if finite else None
    return dict(location_recall=average(recalls), location_precision=average(precisions),
                continuous_location_recall=average(continuous), direction_similarity=average(directions),
                location_recall_fine=recalls[0], location_recall_coarse=recalls[1])


def energy_partitions(masks, valid, device):
    # Count pixels of each disjoint class per Haar cell. Ties and no majority stay unassigned.
    import torch.nn.functional as F
    def pool(mask):
        return crop_pool(mask, device, F.avg_pool2d)
    support = pool(valid) == 1
    mass = np.stack([pool(mask) for mask in masks.values()])
    maximum = mass.max(axis=0)
    unanimous_winner = support & (maximum >= .5) & ((mass == maximum).sum(axis=0) == 1)
    regions = {name: unanimous_winner & (mass[i] == maximum) for i, name in enumerate(masks)}
    return {**regions, "other_valid": support & ~unanimous_winner}, support


def energy_rows(modality, maps, valid, masks, partitions, support):
    for direction, (before, after) in maps.items():
        regions, arena = ({**masks, "other_valid": valid & ~np.logical_or.reduce(list(masks.values()))}, valid
                          ) if direction == "spatial_detail" else (partitions, support)
        total0, total1 = before[arena].sum(), after[arena].sum()
        for region, mask in regions.items():
            e0, e1 = before[mask].sum(), after[mask].sum()
            yield dict(modality=modality, direction=direction, region=region, pixels=int(mask.sum()),
                       raw_energy=float(e0), gated_energy=float(e1), retention=ratio(e1, e0),
                       raw_energy_share=ratio(e0, total0), gated_energy_share=ratio(e1, total1),
                       area_share=ratio(mask.sum(), arena.sum()))


def features(models, optical, sar):
    for arm, modules in models.items():
        encoder = modules["encoder"]
        out = [encoder.encoder_level1(encoder.patch_embed(image)) for image in (optical, sar)]
        if arm == "control":
            parts = [tensor for source in out for tensor in
                     (encoder.baseFeature(source), encoder.detailFeature(source))]
            yield arm, out, parts, None
            continue
        lwpd = encoder.lwpd
        if lwpd.mode != "gated" or not isinstance(lwpd.haar, HaarDWT2D):
            raise ValueError("Expected the original gated Haar LWPD-E2")
        parts, diagnostics = lwpd(*out, sar_image=sar, return_diagnostics=True)
        energy = []
        for i, name in enumerate(("optical_gates", "sar_coefficients")):
            bands, size = lwpd.haar(out[i])
            gated = [raw * gate for raw, gate in zip(bands[1:], diagnostics[name].unbind(dim=2))]
            raw_detail = lwpd.haar.inverse((torch.zeros_like(bands[0]), *bands[1:]), size)
            torch.testing.assert_close(lwpd.haar.inverse((torch.zeros_like(bands[0]), *gated), size),
                                       parts[2*i+1])
            channels = out[i].shape[1]
            maps = {direction: (as_map(raw)**2 * channels, as_map(used)**2 * channels)
                    for direction, raw, used in zip(DIRECTIONS, bands[1:], gated)}
            maps["spatial_detail"] = as_map(raw_detail)**2 * channels, as_map(parts[2*i+1])**2 * channels
            energy.append(maps)
        yield arm, out, parts, energy


def sample_candidates(scene, masks, bank, rng):
    for region in REGIONS:
        ys, xs = np.nonzero(masks[region])
        inside = (ys >= 24) & (ys < masks[region].shape[0]-24) & (xs >= 24) & (xs < masks[region].shape[1]-24)
        choices = np.flatnonzero(inside)
        if choices.size:
            i = rng.choice(choices)
            bank[region].append((scene, int(ys[i]), int(xs[i])))


def make_audit(work, bank, pairs, per_region, rng):
    selections = []
    for region in REGIONS:
        pool = bank[region]
        for index in rng.permutation(len(pool))[:per_region]:
            selections.append((region, *pool[index]))
    # Keep the visible reference sheet blind to the proxy class.
    rows, labels = [], []
    for index, k in enumerate(rng.permutation(len(selections)), 1):
        region, scene, y, x = selections[k]
        bgr = cv2.imread(str(pairs[scene][0]), cv2.IMREAD_COLOR)
        sar = cv2.imread(str(pairs[scene][1]), cv2.IMREAD_GRAYSCALE)
        optical = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        ref = [cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)[:, :, 0], sar]
        valid = valid_support(sar)
        masks = region_masks([structure(image, valid) for image in ref], valid, SETTINGS["default"])
        window = np.s_[y-24:y+24, x-24:x+24]
        sar_rgb = cv2.cvtColor(sar, cv2.COLOR_GRAY2RGB)
        pair = np.concatenate((optical[window], sar_rgb[window]), axis=1)
        marker = pair.copy()
        for xx in (24, 72):
            cv2.drawMarker(marker, (xx, 24), (255, 200, 0), markerType=cv2.MARKER_CROSS, markerSize=7)
        mask_rgb = np.repeat((masks[region][window].astype(np.uint8)*255)[..., None], 3, axis=2)
        panel = np.concatenate((marker, mask_rgb), axis=1)
        folder = work / "audit"
        folder.mkdir(exist_ok=True)
        name = f"roi_{index:03d}"
        Image.fromarray(marker).resize((384, 192), Image.Resampling.NEAREST).save(folder / f"{name}_blind.png")
        Image.fromarray(panel).resize((576, 192), Image.Resampling.NEAREST).save(folder / f"{name}_proxy.png")
        rows.append(dict(roi_id=name, scene_id=scene, y=y, x=x, human_class="", terrain="", confidence="", notes=""))
        labels.append(dict(roi_id=name, proxy_region=region))
    if rows:
        write_csv(work / "audit" / "human_review.csv", rows)
        write_csv(work / "audit" / "proxy_key.csv", labels)
    return len(rows)


def robustness(structure_rows):
    lookup = {(r["scene_id"], r["setting"], r["arm"], r["node"], r["modality"], r["reference"], r["region"])
              : r["location_recall"] for r in structure_rows}
    scenes = sorted({r["scene_id"] for r in structure_rows}, key=int)
    result = []
    hypotheses = ("H1_base_shared", "H2_optical_owner", "H2_sar_owner")
    for setting in SETTINGS:
        for scene in scenes:
            for hypothesis in hypotheses:
                if hypothesis == "H1_base_shared":
                    pairs = [(lookup[scene, setting, arm, "base", mod, mod, "shared"])
                             for mod in MODALITIES for arm in ("lwpd", "control")]
                    effect = (pairs[0] - pairs[1] + pairs[2] - pairs[3]) / 2 if None not in pairs else None
                else:
                    owner = hypothesis.split("_")[1]
                    other = "sar" if owner == "optical" else "optical"
                    a, b = (lookup[scene, setting, "lwpd", "detail", mod, owner, f"{owner}_only"]
                            for mod in (owner, other))
                    effect = a - b if a is not None and b is not None else None
                result.append(dict(scene_id=scene, setting=setting, hypothesis=hypothesis, effect=effect))
    return result


def statistical_summary(rows):
    rng = np.random.default_rng(SEED)
    groups = defaultdict(list)
    for row in rows:
        values = groups[row["setting"], row["hypothesis"]]
        if row["effect"] is not None:
            values.append(row["effect"])
    summaries = []
    for (setting, hypothesis), values in groups.items():
        n = len(values)
        row = dict(setting=setting, hypothesis=hypothesis, n=n, mean=None, median=None, std=None,
                   improved_n=0, ci_low=None, ci_high=None, p_sign_flip=None, p_holm=None)
        if n:
            data = np.asarray(values)
            row.update(mean=float(data.mean()), median=float(np.median(data)), std=float(data.std()),
                       improved_n=int((data > 0).sum()))
            if n >= 2:
                draws = data[rng.integers(n, size=(RESAMPLES, n))].mean(axis=1)
                row["ci_low"], row["ci_high"] = map(float, np.quantile(draws, (.025, .975)))
                if setting == "default":
                    noise = (rng.choice([-1, 1], size=(RESAMPLES, n)) * data).mean(axis=1)
                    row["p_sign_flip"] = float((1 + (np.abs(noise) >= abs(data.mean()) - EPS).sum()) /
                                               (RESAMPLES + 1))
        summaries.append(row)
    primary = sorted((r for r in summaries if r["p_sign_flip"] is not None), key=lambda r: r["p_sign_flip"])
    adjusted = 0.
    for index, row in enumerate(primary):
        adjusted = max(adjusted, min(1., row["p_sign_flip"] * (3-index)))
        row["p_holm"] = adjusted
    return summaries


def report(path, ids, summary, audit_n):
    lines = ["# LWPD-E2 跨模态信息归因 · Batch 1", "",
             f"正式 train8000 固定 val64 的 {len(ids)} 景。比较同一输入上的两个冻结检查点。",
             "默认区域使用 P90、方向余弦 0.8 和连贯性 0.5。六组敏感性对照逐项改变阈值。"
             "方向、位置与形态连续性分开记录。位置以两尺度容差 1/2 像素匹配，"
             "连续性要求预测边缘连通成分至少 8 像素。", "",
             "H1 比较共有区中 LWPD Base 相对原版 Base 的两源位置召回。"
             "H2 在指定源的独有区比较同一源边缘在本源 Detail 与对侧 Detail 的位置召回。"
             "单位为逐景召回率差。区间重采样景，默认三个比较做 Holm 校正。"
             "敏感性组只用于考察方向稳定性。", "",
             "| 阈值方案 | 对照 | 景数 | 均值 | 中位数 | 改善景数 | 均值 95% CI | Holm p |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    def cell(value):
        return "—" if value is None else f"{value:.5g}"
    for r in summary:
        lines.append(f'| {r["setting"]} | {r["hypothesis"]} | {r["n"]} | {cell(r["mean"])} | '
                     f'{cell(r["median"])} | {r["improved_n"]} | {cell(r["ci_low"])} 至 {cell(r["ci_high"])} | '
                     f'{cell(r["p_holm"])} |')
    lines.extend(("", "区域和能量份额是代理证据。不确定纹理未标注为噪声。Haar 单元按区域覆盖分配，"
                  "不足半数或并列的单元并入 other_valid，份额分母仅含有效支撑。", "",
                  f"人工核验包包含 {audit_n} 个局部区域。先看 audit 中的 blind 图并填写 human_review.csv，"
                  "再用 proxy_key.csv 核对代理分类。图中左侧为光学、右侧为 SAR，十字标示待核验点。"
                  "附带 proxy 图的第三栏为代理区域掩码。", ""))
    path.write_text("\n".join(lines), encoding="utf-8")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cuda"], default="cuda")
    parser.add_argument("--metric-profile", choices=["paper"], default="paper")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--scene-id", help="Run a single val64 scene for smoke verification")
    args = parser.parse_args()
    meta = read_json(ARCHIVE)
    manifest = Path(meta["val_manifest"])
    training = Path(meta["training_manifest"])
    split, _ = manifest_pairs(DATA, manifest)
    pairs = {pair[0].stem: pair for pair in split["val"]}
    ids = meta["scene_ids"]
    if (sha256_file(manifest) != meta["val_manifest_sha256"]
        or sha256_file(training) != meta["training_manifest_sha256"]
        or list(pairs) != ids or len(ids) != 64 or meta["metric_profile"] != args.metric_profile
        or meta["output_policy"] != "saved_rgb_uint8_then_y"
        or not set(ids) <= set(read_json(training)["splits"]["val"])):
        raise ValueError("Expected the archived train8000 validation protocol")
    if args.scene_id and args.scene_id not in pairs:
        parser.error("--scene-id must belong to the fixed val64")
    ids = [args.scene_id] if args.scene_id else ids
    device = cuda_device(args.device)
    models = {}
    for arm in ("control", "lwpd"):
        record = meta["checkpoints"][arm]
        path = Path(record["checkpoint"])
        if sha256_file(path) != record["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint hash mismatch: {arm}")
        with torch.serialization.safe_globals([WindowsPath]):
            models[arm], _ = load_variant_models(path, args.device, requested=VARIANTS[arm])
    work = pending(args.output_dir)
    geometry, masks_rows, energy, audit = [], [], [], defaultdict(list)
    rng = np.random.default_rng(SEED)
    for i, scene in enumerate(ids, 1):
        _, _, _, (optical, sar) = source_pair(pairs[scene], device)
        images = [quantize(image) for image in (optical, sar)]
        valid = valid_support(images[1])
        evidence = [structure(image, valid) for image in images]
        labels = {name: region_masks(evidence, valid, values) for name, values in SETTINGS.items()}
        references = [edge_evidence(image.astype(float) / 255, valid) for image in images]
        sample_candidates(scene, labels["default"], audit, rng)
        for setting, masks in labels.items():
            for region, mask in masks.items():
                original = labels["default"][region]
                masks_rows.append(dict(scene_id=scene, setting=setting, region=region, pixels=int(mask.sum()),
                                       valid_share=ratio(mask.sum(), valid.sum()),
                                       jaccard_vs_default=ratio((mask & original).sum(), (mask | original).sum())))
        for arm, encoded, parts, bands in features(models, optical, sar):
            for node, tensors in (("encoder", encoded), ("base", parts[::2]), ("detail", parts[1::2])):
                for modality, values in zip(MODALITIES, tensors):
                    edges = edge_evidence(as_map(values), valid)
                    for setting, masks in labels.items():
                        for region, mask in masks.items():
                            for target, source_edges in zip(MODALITIES, references):
                                geometry.append(dict(scene_id=scene, setting=setting, arm=arm, node=node,
                                                     modality=modality, reference=target, region=region,
                                                     **location_metrics(edges, source_edges, mask)))
            if bands is not None:
                for setting, masks in labels.items():
                    partitions, support = energy_partitions(masks, valid, optical.device)
                    for modality, maps in zip(MODALITIES, bands):
                        energy.extend(dict(scene_id=scene, setting=setting, **r)
                                      for r in energy_rows(modality, maps, valid, masks, partitions, support))
        if i == 1 or i % 8 == 0 or i == len(ids):
            print(f"Batch 1 {i}/{len(ids)}: {scene}", flush=True)
    effects = robustness(geometry)
    summary = statistical_summary(effects)
    for name, rows in (("shared_private_structure", geometry), ("region_robustness", masks_rows),
                       ("detail_information_attribution", energy), ("structure_paired_effects", effects),
                       ("structure_statistics", summary)):
        write_csv(work / f"{name}.csv", rows)
    audit_n = make_audit(work, audit, pairs, 10, rng)
    report(work / "diagnosis.md", ids, summary, audit_n)
    write_json(work / "run_metadata.json", dict(
        batch=1, dataset="QXS-SAROPT", split="val64", scene_ids=ids, checkpoints=meta["checkpoints"],
        split_manifest=manifest.as_posix(), split_manifest_sha256=meta["val_manifest_sha256"],
        training_manifest=training.as_posix(), training_manifest_sha256=meta["training_manifest_sha256"],
        reference_protocol=dict(metric_profile=args.metric_profile, output_policy=meta["output_policy"]),
        stage_one_archive=ARCHIVE.as_posix(), archive_sha256=sha256_file(ARCHIVE),
        region_settings=SETTINGS, geometry_scales=SCALES, random_seed=SEED, resamples=RESAMPLES,
        audit_crops=audit_n, precision="fp32_no_tf32", device=device_identity(device),
        script_sha256=sha256_file(Path(__file__)),
    ))
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    work.rename(args.output_dir)
    print(args.output_dir)


if __name__ == "__main__":
    main()
