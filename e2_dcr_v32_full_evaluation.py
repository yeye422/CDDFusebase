"""Source-only val200 controls and fixed cross-epoch MS-SSIM cohorts."""

import csv
import hashlib
import math
from pathlib import Path, WindowsPath
from statistics import mean

import cv2
import torch

from direct_fusion import DirectFusionCDDFuse
from e2_dcr_v32 import ARMS, EPS, ETA, Bands, LaplacianPyramid, direction_weights, nonzero_sqrt, relation
from e2_dcr_v32_full import WINDOWS, window_moments
from run_dcfd_frozen import quantize, source_pair
from run_e2_aspr_pilot import METRICS, summarize, write_csv
from run_e2_dcr_v32 import VAL200
from run_e2_iccr_screen import PAIR_FIELDS, score
from run_e2_mcrl_pilot import pending
from run_qxs_reference_test1000 import DATA, MANIFEST, read_image, read_json, write_json
from train_direct_fusion import sha256_file
from utils.dataset_os import manifest_pairs
from utils.fusion_metrics import DEFAULT_PROFILE

ANALYTIC = ("variance_signed_max", "variance_polarity_weighted")
OUTPUT_POLICY = "optical_fallback_then_clamp_uint8"
MATURE = "LWPD-E2-E16"
V2_H = "V2-H-R4"
V2_META = Path("models/e2_scfr_matched_continue_v1/matched_adamw_restart/epoch_004/V2-H-Continue/run_metadata.json")
MS_FIELDS = ("MS_SSIM", "MS_SSIM_O", "MS_SSIM_S")


def compose_output(prediction, optical, valid):
    return torch.where(valid, prediction, optical)


def ms_finite(rows):
    columns = (METRICS.index(MS_FIELDS[0]), *(PAIR_FIELDS.index(key) for key in MS_FIELDS[1:]))
    return {key: [math.isfinite(row[0 if i == 0 else 1][column]) for row in rows]
            for i, (key, column) in enumerate(zip(MS_FIELDS, columns))}


def baseline_coverage(ids, fixed, results):
    fixed_set = {key: set(value) for key, value in fixed.items()}
    result = {}
    for name, rows in results.items():
        finite = ms_finite(rows)
        result[name] = {}
        for key in MS_FIELDS:
            missing = [scene for scene, good in zip(ids, finite[key]) if scene in fixed_set[key] and not good]
            result[name][key] = dict(reference_count=len(fixed[key]), newly_invalid_count=len(missing),
                                     newly_invalid_scene_ids=missing)
    return result


def load_reference_models(parent, parent_record, device):
    v2 = read_json(V2_META)
    v2_checkpoint = Path(v2["checkpoint"])
    if v2["epoch"] != 4 or v2["arm"] != "V2-H-Continue" or sha256_file(v2_checkpoint) != v2["checkpoint_sha256"]:
        raise ValueError("V2-H R4 checkpoint provenance mismatch")
    with torch.serialization.safe_globals([WindowsPath]):
        v2_state = torch.load(v2_checkpoint, map_location="cpu", weights_only=True)
    models = {}
    for name, state in ((MATURE, parent), (V2_H, v2_state)):
        model = DirectFusionCDDFuse("lwpd_e2")
        model.load_state_dict(state["model"], strict=True)
        models[name] = model.to(device).eval()
    return models, {MATURE: parent_record, V2_H: {key: v2[key] for key in ("checkpoint", "checkpoint_sha256")}}


@torch.inference_mode()
def evaluate_baselines(output, parent, parent_record, manifest, device, external, invalid_threshold, group):
    if output.exists():
        raise FileExistsError(output)
    models, checkpoints = load_reference_models(parent, parent_record, device)
    if manifest == VAL200 and read_json(VAL200)["parent_manifest_sha256"] != sha256_file(MANIFEST):
        raise ValueError("Unexpected validation parent manifest")
    splits, _ = manifest_pairs(DATA, manifest)
    pairs = splits["val"]
    if len(pairs) != (1000 if manifest == MANIFEST else 200):
        raise ValueError("Unexpected reference validation cohort")
    ids = [pair[0].stem for pair in pairs]
    file_hashes = {name: hashlib.sha256() for name in external}
    for name, folder in external.items():
        if any(not (folder / f"{scene}.png").is_file() for scene in ids):
            raise FileNotFoundError(f"{name} lacks fused PNGs for the requested validation cohort: {folder}")
    results = {name: [] for name in (*models, *external)}
    for index, pair in enumerate(pairs, 1):
        _, sar_u8, ycc, (o, s) = source_pair(pair, device)
        valid = s > invalid_threshold
        predictions = {name: model(o, s) for name, model in models.items()}
        for name, folder in external.items():
            path = folder / f"{pair[0].stem}.png"
            gray = read_image(path, cv2.IMREAD_UNCHANGED)
            if gray.shape != sar_u8.shape or str(gray.dtype) != "uint8":
                raise ValueError(f"External prediction must be native-size grayscale uint8: {path}")
            file_hashes[name].update(f"{pair[0].stem}:{sha256_file(path)}\n".encode())
            predictions[name] = torch.as_tensor(gray, device=device)[None, None].float() / 255.
        for name, prediction in predictions.items():
            results[name].append(score(quantize(compose_output(prediction, o, valid)), ycc[:, :, 0], sar_u8))
        if index == 1 or index % 50 == 0:
            print(f"Baseline validation {index}/{len(pairs)}", flush=True)
    work = pending(output)
    for name in results:
        (work / name).mkdir()
    metrics = summarize(work, ids, results, [(MATURE, name) for name in results if name != MATURE],
                        diagnostic_fields=(), source_metrics=PAIR_FIELDS)
    fixed = {key: [scene for scene, finite in zip(ids, flags) if finite]
             for key, flags in ms_finite(results[MATURE]).items()}
    write_json(work / "fixed_baseline_ms_ssim.json", fixed)
    meta = dict(group=group, scene_ids=ids, metrics=metrics, checkpoint_records=checkpoints,
               metric_profile=DEFAULT_PROFILE, output_policy=OUTPUT_POLICY, inference_precision="fp32",
               invalid_threshold=invalid_threshold, split_manifest=manifest.as_posix(), split_manifest_sha256=sha256_file(manifest),
               source_sha256=sha256_file(Path(__file__)), external={name: dict(folder=path.as_posix(),
                   ordered_gray_sha256=file_hashes[name].hexdigest()) for name, path in external.items()})
    write_json(work / "run_metadata.json", meta)
    work.rename(output)
    return meta


def variance_preserving_base(optical, sar, valid):
    count = valid.sum(dim=(-2, -1), keepdim=True).clamp_min(1)
    means = [torch.where(valid, x, 0.).sum(dim=(-2, -1), keepdim=True) / count for x in (optical, sar)]
    centered = [torch.where(valid, x - mu, 0.) for x, mu in zip((optical, sar), means)]
    avg = .5 * (centered[0] + centered[1])
    so, ss, sa = (nonzero_sqrt(x.square().sum(dim=(-2, -1), keepdim=True) / count) for x in (*centered, avg))
    fallback = torch.where(so >= ss, centered[0], centered[1]) / torch.maximum(so, ss).clamp_min(EPS)
    unit = torch.where(sa > EPS, avg / sa.clamp_min(EPS), fallback)
    return torch.where(valid, .5 * (means[0] + means[1]) + .5 * (so + ss) * unit, 0.)


def analytic_predictions(pyramid, optical, sar, valid, taus):
    bands, masks = pyramid.decompose(torch.cat((optical, sar), dim=1), valid)
    m0, m1, m2 = masks
    base = variance_preserving_base(*bands.base.split(1, dim=1), m2)
    maximum, coordinated = [], []
    for index, (detail, mask) in enumerate(((bands.r1, m1), (bands.r0, m0)), 1):
        o, s = detail.split(1, dim=1)
        maximum.append(torch.where(o.abs() >= s.abs(), o, s))
        _, squares, crosses, eligible = window_moments(torch.cat((o, detail), dim=1), mask, WINDOWS[index], centered=False)
        tau = taus[index]
        wo, ws, _ = direction_weights(nonzero_sqrt(squares[1]), nonzero_sqrt(squares[2]), tau)
        _, beta, use_optical = relation(squares, crosses, eligible, tau, ETA)
        flip = 1. - 2. * torch.where(eligible, beta, 0.)
        coordinated.append(wo * o * torch.where(use_optical, 1., flip) + ws * s * torch.where(use_optical, flip, 1.))
    images = [pyramid.reconstruct(Bands(base, *details), masks)[1] for details in (maximum, coordinated)]
    return [compose_output(image, optical, valid) for image in images]


@torch.inference_mode()
def evaluate_analytic(output, protocol, taus, device, invalid_threshold):
    if output.exists():
        raise FileExistsError(output)
    splits, _ = manifest_pairs(DATA, VAL200)
    pairs = splits["val"]
    if len(pairs) != 200 or read_json(VAL200)["parent_manifest_sha256"] != protocol["split_manifest_sha256"]:
        raise ValueError("Unexpected fixed val200 cohort")
    pyramid = LaplacianPyramid().to(device)
    ids, results = [], {name: [] for name in ANALYTIC}
    for pair in pairs:
        _, sar_u8, ycc, (o, s) = source_pair(pair, device)
        ids.append(pair[0].stem)
        for method, image in zip(ANALYTIC, analytic_predictions(pyramid, o, s, s > invalid_threshold, taus)):
            results[method].append(score(quantize(image), ycc[:, :, 0], sar_u8))
        if len(ids) == 1 or len(ids) % 50 == 0:
            print(f"Analytic val200: {len(ids)}/{len(pairs)}", flush=True)
    work = pending(output)
    for method in ANALYTIC:
        (work / method).mkdir()
    metrics = summarize(work, ids, results, [ANALYTIC], diagnostic_fields=(), source_metrics=PAIR_FIELDS)
    write_json(work / "run_metadata.json", dict(protocol=protocol, scene_ids=ids, metrics=metrics,
               split_manifest=VAL200.as_posix(), split_manifest_sha256=sha256_file(VAL200),
               metric_profile=DEFAULT_PROFILE, output_policy=OUTPUT_POLICY, source_only=True,
               source_sha256=sha256_file(Path(__file__)), inference_precision="fp32"))
    work.rename(output)


def score_table(file, ids):
    with file.open(encoding="utf-8-sig", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["image"] not in ("mean", "std")]
    if [row["image"] for row in rows] != ids:
        raise ValueError(f"Unexpected scene order in {file}")
    return rows


def read_scores(archive, names, ids):
    result = {}
    for name in names:
        main = score_table(archive / name / "metrics.csv", ids)
        split = score_table(archive / name / "diagnostics.csv", ids)
        result[name] = [(tuple(float(a[key]) for key in METRICS), tuple(float(b[key]) for key in PAIR_FIELDS), ())
                        for a, b in zip(main, split)]
    return result


def baseline_scores(archive, manifest, ids, invalid_threshold):
    meta = read_json(archive / "run_metadata.json")
    if (meta["scene_ids"], meta["split_manifest_sha256"], meta["metric_profile"], meta["output_policy"],
            meta["inference_precision"], meta["source_sha256"], meta["invalid_threshold"]) != (
            ids, sha256_file(manifest), DEFAULT_PROFILE, OUTPUT_POLICY, "fp32", sha256_file(Path(__file__)), invalid_threshold):
        raise ValueError("Baselines use a different cohort, implementation or scoring protocol")
    results = read_scores(archive, (*meta["checkpoint_records"], *meta["external"]), ids)
    fixed = read_json(archive / "fixed_baseline_ms_ssim.json")
    if fixed != {key: [scene for scene, keep in zip(ids, flags) if keep]
                 for key, flags in ms_finite(results[MATURE]).items()}:
        raise ValueError("Mature E2 MS-SSIM cohort does not match its archived raw scores")
    return results, fixed, meta


def analytic_scores(archive, protocol, ids):
    meta = read_json(archive / "run_metadata.json")
    if (meta["protocol"], meta["scene_ids"], meta["split_manifest_sha256"], meta["metric_profile"],
            meta["output_policy"], meta["inference_precision"], meta["source_sha256"]) != (
            protocol, ids, sha256_file(VAL200), DEFAULT_PROFILE, OUTPUT_POLICY, "fp32", sha256_file(Path(__file__))):
        raise ValueError("Analytic references use a different cohort, implementation or scoring protocol")
    return read_scores(archive, ANALYTIC, ids)


def fixed_ms_trend(output, runs):
    charts, ids, reference = {}, None, None
    input_hashes = {}
    for epoch, directory in sorted(runs.items()):
        meta = read_json(directory / "run_metadata.json")
        if meta["epoch"] != epoch:
            raise ValueError(f"Wrong epoch in {directory}")
        fingerprint = tuple(meta[key] for key in ("protocol", "split_manifest_sha256", "metric_profile",
                                                  "output_policy", "inference_precision"))
        if ids is None:
            ids, reference = meta["scene_ids"], fingerprint
        if meta["scene_ids"] != ids or fingerprint != reference:
            raise ValueError(f"Incompatible trend cohort or evaluation settings: {directory}")
        charts[epoch] = {}
        input_hashes[str(epoch)] = {}
        for name in ARMS:
            files = [directory / name / file for file in ("metrics.csv", "diagnostics.csv")]
            input_hashes[str(epoch)][name] = {file.as_posix(): sha256_file(file) for file in files}
            main, side = (score_table(file, ids) for file in files)
            charts[epoch][name] = [tuple(float(row[key]) for row, key in zip((a, b, b), MS_FIELDS))
                                   for a, b in zip(main, side)]
    cohorts, summary = {}, []
    for column, metric in enumerate(MS_FIELDS):
        common = [i for i in range(len(ids)) if all(math.isfinite(method[i][column])
                  for arms in charts.values() for method in arms.values())]
        cohorts[metric] = [ids[i] for i in common]
        for epoch, arms in charts.items():
            left, right = [[arms[arm][i][column] for i in common] for arm in ARMS]
            values = (mean(left), mean(right), mean(b - a for a, b in zip(left, right))) if common else (None,) * 3
            summary.append((metric, epoch, len(common), *values))
    work = pending(output)
    write_csv(work / "fixed_ms_ssim_trend.csv", ("metric", "epoch", "common_count", *ARMS, "DCR_minus_E2"), summary)
    write_json(work / "fixed_scene_ids.json", dict(epochs=sorted(runs), protocol=reference[0], input_sha256=input_hashes,
               scene_ids=cohorts, excluded={key: [scene for scene in ids if scene not in set(keep)]
                                            for key, keep in cohorts.items()}))
    work.rename(output)
