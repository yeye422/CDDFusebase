"""Run the three frozen Optical Base E2 mechanism diagnostics."""

import argparse
import os
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy.stats import rankdata

from e2_frozen_decoder_response import paired_layer_summary, scene_response
from e2_frozen_mechanism_inputs import (
    ROOT,
    audit_masks,
    baseline_rows,
    cached_report,
    lock,
    model_from,
    publish,
    sar_geometry,
)
from e2_frozen_relation_evidence import ROI_LABELS, scene_relationship
from e2_frozen_substitution_controls import AREAS, DOSES, FIELDS, paired_cases, scene_substitution
from rjrf_evaluation import paired_stats
from run_dcfd_frozen import source_pair
from run_e2_aspr_pilot import summarize, write_csv
from run_e2_dcr_v32_full import register_results
from run_e2_iccr_screen import PAIR_FIELDS
from run_e2_iccr_validation import cuda_device
from run_e2_mcrl_pilot import pending
from run_qxs_reference_test1000 import read_json, write_json
from train_direct_fusion import sha256_file

SCRIPT = Path(__file__).resolve()
SOURCES = (
    SCRIPT.name,
    "e2_frozen_mechanism_inputs.py",
    "e2_base_anchor.py",
    "direct_fusion.py",
    "net.py",
    "lwpd.py",
    "run_e2_iccr_screen.py",
    "utils/fusion_metrics.py",
    "utils/reference_metrics.py",
    "utils/Evaluator.py",
)
STAGE_SOURCES = {
    "audit": (),
    "decoder": ("e2_frozen_decoder_response.py", "diagnose_fcsr_decoder.py"),
    "relation": ("e2_frozen_relation_evidence.py", "e2_local_correspondence.py"),
    "substitute": ("e2_frozen_substitution_controls.py", "e2_substitution_probe.py", "e2_mcrl_v31_loss.py"),
}
HISTORICAL_ADDITION = Path("test_result/e2_mcrl_v31/p0_probe/paired_comparison.csv")
DISPLACEMENT = (
    "scene",
    "axis",
    "synthetic_shift_grid_pixels",
    "radius",
    "arm",
    "support",
    "accepted",
    "epe_all",
    "epe_accepted",
    "margin",
    "double_rejection_rate",
    "jump_rate",
)
RELATION_METRICS = (
    "epe_all",
    "epe_accepted",
    "margin",
    "double_rejection_rate",
    "jump_rate",
    "accepted_fraction",
)


def roi_candidates(pairs, device):
    for pair in pairs:
        _, sar, ycc, _ = source_pair(pair, device)
        o, s = (im.astype(np.float32) / 255.0 for im in (ycc[..., 0], sar))
        valid, _, interior = sar_geometry(sar)

        def edge(x):
            return cv2.magnitude(cv2.Sobel(x, cv2.CV_32F, 1, 0), cv2.Sobel(x, cv2.CV_32F, 0, 1))

        go, gs = (edge(cv2.GaussianBlur(x, (5, 5), 1.0)) for x in (o, s))
        scatter = np.maximum(0, s - cv2.medianBlur(sar, 7).astype(np.float32) / 255.0)
        texture = np.abs(s - cv2.GaussianBlur(s, (5, 5), 1.0))
        maps = {
            "strong_scatter": scatter,
            "coincident_edges": np.minimum(go, gs),
            "weak_structure_texture": texture / (1 + gs),
            "interior_zero": interior,
            "edge_disagreement": np.abs(go - gs),
        }
        for key, data in maps.items():
            boxes = []
            for y in range(0, s.shape[0], 32):
                for x in range(0, s.shape[1], 32):
                    ys, xs = slice(y, y + 32), slice(x, x + 32)
                    mask = valid[ys, xs]
                    if mask.size and mask.mean() >= 0.8:
                        boxes.append(
                            (
                                float(data[ys, xs][mask].mean()),
                                x,
                                y,
                                min(x + 32, s.shape[1]),
                                min(y + 32, s.shape[0]),
                            )
                        )
            if boxes:
                value, x, y, x1, y1 = max(boxes)
                if value > 0:
                    yield pair[0].stem, key, x, y, x1, y1, value


def audit(work, ids, pairs, model, device, smoke):
    if work is not None:
        audit_masks(work)
    results = {"Optical-Base-E2-E16": list(baseline_rows(model, pairs, device))}
    candidates = list(roi_candidates(pairs, device))
    if work is None:
        print(
            f"Audit smoke: {len(results['Optical-Base-E2-E16'])} score rows; {len(candidates)} ROI proposals."
        )
        return {}
    (work / "Optical-Base-E2-E16").mkdir()
    metrics = summarize(work, ids, results, [], diagnostic_fields=(), source_metrics=PAIR_FIELDS)
    write_csv(work / "roi_candidates.csv", ("scene", "proxy", "x0", "y0", "x1", "y1", "score"), candidates)
    return metrics


def decoder(work, ids, pairs, model, device, smoke):
    recons, moments, internal, effects, traces, channels, status = [], [], [], [], [], [], []
    for i, (scene, pair) in enumerate(zip(ids, pairs), 1):
        a, b, c, (d, e, f), state = scene_response(
            scene, pair, model, device, fractions=(0.01,) if smoke else (0.01, 0.03, 0.05)
        )
        recons.extend(a)
        moments.extend(b)
        internal.extend(c)
        effects.extend(d)
        traces.extend(e)
        channels.extend(f)
        status.append((scene, state))
        print(f"Decoder {i}/{len(ids)} scene {scene}: {state}", flush=True)
    if work is None:
        if not effects or not traces:
            raise ValueError("Smoke scene did not yield equal-RMS and JVP traces")
        print(f"Decoder smoke: {len(effects)} output responses, {len(traces)} layer rows.")
        return
    write_csv(
        work / "source_reconstruction.csv",
        (
            "scene",
            "source",
            "reconstruction_ssim",
            "candidate_edge_pixels",
            "single_source_edge_transfer",
            "fused_edge_transfer",
        ),
        recons,
    )
    write_csv(work / "layer_channel_statistics.csv", ("scene", "site", "channel", "mean", "variance"), moments)
    write_json(
        work / "attention_and_gates.json",
        [dict(scene=s, block=b, kind=k, head=h, values=v) for s, b, k, h, v in internal],
    )
    write_csv(
        work / "output_responses.csv",
        (
            "scene",
            "source",
            "method",
            "input_fraction",
            "raw_source_rms",
            "fusion_passage_rms_per_unit",
            "fused_response_rms_per_unit",
            "tau_to_single_source",
        ),
        effects,
    )
    write_csv(
        work / "layer_response.csv",
        (
            "scene",
            "input_fraction",
            "site",
            "O_rms_per_unit",
            "S_rms_per_unit",
            "O_over_S",
            "input_site",
            "relative_O_over_S",
        ),
        traces,
    )
    write_csv(
        work / "layer_channel_response.csv",
        ("scene", "source", "input_fraction", "site", "channel", "rms_per_unit"),
        channels,
    )
    write_csv(
        work / "layer_summary.csv",
        (
            "input_fraction",
            "site",
            "scene_count",
            "O_minus_S",
            "ci_low",
            "ci_high",
            "median_O_over_S",
            "median_relative_O_over_S",
        ),
        paired_layer_summary(traces),
    )
    source_effects = []
    for side in ("O", "S"):
        values = [x for x in recons if x[1] == side and x[-1] is not None and x[-2] is not None]
        left = np.array([x[-2] for x in values])
        right = np.array([x[-1] for x in values])
        if values:
            stat = paired_stats(
                {"single": left, "fused": right}, np.ones(len(values), dtype=bool), "single", "fused"
            )
            source_effects.append(
                (
                    side,
                    len(values),
                    stat["baseline"],
                    stat["candidate"],
                    stat["delta"],
                    *(stat["ci95"] or (None, None)),
                )
            )
    write_csv(
        work / "edge_transfer_paired.csv",
        ("source", "scene_count", "single", "fused", "delta", "ci_low", "ci_high"),
        source_effects,
    )
    write_csv(work / "scene_status.csv", ("scene", "status"), status)


def relationship_summary(rows):
    groups = defaultdict(lambda: defaultdict(dict))
    for scene, axis, distance, radius, arm, n, k, *raw in rows:
        groups[axis, distance, radius][arm][scene] = (*raw, k / n if n else None)
    for (axis, distance, radius), arms in groups.items():
        ids = tuple(arms["R3b"])
        for index, metric in enumerate(RELATION_METRICS):
            values = {
                arm: np.asarray([by_scene[s][index] for s in ids], dtype=float)
                for arm, by_scene in arms.items()
            }
            for other in ("R3a", "R3b_raw", "Rold", "R4a", "R4b"):
                common = np.isfinite(values[other]) & np.isfinite(values["R3b"])
                stat = paired_stats(values, common, other, "R3b")
                yield (
                    axis,
                    distance,
                    radius,
                    other,
                    "R3b",
                    metric,
                    stat["count"],
                    stat["baseline"],
                    stat["candidate"],
                    stat["delta"],
                    *(stat["ci95"] or (None, None)),
                )


def read_rois(path, ids):
    if path is None:
        return {}
    out = defaultdict(list)
    for roi in read_json(path)["rois"]:
        scene, label, box = str(roi["scene"]), roi["label"], roi["xyxy"]
        if (
            scene not in ids
            or label not in ROI_LABELS
            or len(box) != 4
            or not all(isinstance(k, int) for k in box)
        ):
            raise ValueError(f"Invalid diagnostic ROI: {roi}")
        x0, y0, x1, y1 = box
        if not (0 <= x0 < x1 and 0 <= y0 < y1):
            raise ValueError("ROI coordinates must be original-image half-open xyxy")
        out[scene].append((label, box))
    return out


def score_rois(scene, rois, maps, valid):
    v = valid[0, 0].cpu().numpy()
    distributions = defaultdict(list)
    for label, (x, y, x1, y1) in rois:
        if x1 > v.shape[1] * 2 or y1 > v.shape[0] * 2:
            raise ValueError(f"ROI outside scene {scene}")
        region = np.s_[y // 2 : (y1 + 1) // 2, x // 2 : (x1 + 1) // 2]
        for arm, t in maps.items():
            m = t[0, 0].cpu().numpy()
            if v.any():
                data = m[region][v[region]]
                if data.size:
                    threshold = np.quantile(m[v], 0.8)
                    distributions[arm, label].append((data, float(((data >= threshold) & (data > 0)).mean())))
    for (arm, label), rows in distributions.items():
        n = sum(len(row[0]) for row in rows)
        yield (
            scene,
            arm,
            label,
            n,
            float(np.concatenate([r[0] for r in rows]).mean()),
            sum(len(a) * b for a, b in rows) / n,
        )
    for arm in maps:
        positive = [d for label in ("line", "point") for d, _ in distributions.get((arm, label), ())]
        negative = [d for d, _ in distributions.get((arm, "speckle"), ())]
        if positive and negative:
            a, b = np.concatenate(positive), np.concatenate(negative)
            auc = (rankdata(np.r_[a, b])[: len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b))
            fisher = (a.mean() - b.mean()) ** 2 / max(1e-12, a.var() + b.var())
            yield (scene, arm, "AUROC_Fisher", len(a) + len(b), float(auc), float(fisher))


def relation(work, ids, pairs, model, device, smoke, roi_path):
    rois = read_rois(roi_path, ids)
    rows, region, distributions = [], [], []
    for i, (scene, pair) in enumerate(zip(ids, pairs), 1):
        displacement, maps, valid = scene_relationship(scene, pair, model, device)
        rows.extend(displacement)
        region.extend(score_rois(scene, rois.get(scene, ()), maps, valid))
        for arm, values in maps.items():
            v = values[valid].cpu().numpy()
            distributions.append(
                (scene, arm, len(v), *(np.quantile(v, (0.1, 0.5, 0.9)).tolist() if len(v) else [None] * 3))
            )
        print(f"Relation {i}/{len(ids)} scene {scene}", flush=True)
    if work is None:
        print(f"Relation smoke: {len(rows)} synthetic displacement comparisons.")
        return
    write_csv(work / "synthetic_displacement.csv", DISPLACEMENT, rows)
    write_csv(
        work / "paired_relation.csv",
        (
            "axis",
            "shift_grid_pixels",
            "radius",
            "control",
            "candidate",
            "metric",
            "scene_count",
            "control_mean",
            "candidate_mean",
            "delta",
            "ci_low",
            "ci_high",
        ),
        relationship_summary(rows),
    )
    write_csv(
        work / "evidence_distribution.csv", ("scene", "arm", "support", "p10", "p50", "p90"), distributions
    )
    write_csv(
        work / "roi_evidence.csv",
        ("scene", "arm", "label", "pixels", "mean_score_or_auroc", "top20_fraction_or_fisher"),
        region,
    )
    write_json(
        work / "roi_status.json",
        dict(
            annotated_scenes=sorted(rois),
            observations=len(region),
            status="annotated" if region else "no_labelled_roi_observations",
            classes=ROI_LABELS,
        ),
    )


def substitution_screen(contrasts):
    grouped = defaultdict(dict)
    for mode, area, dose, left, right, metric, count, _, _, delta, relative, low, high in contrasts:
        grouped[mode, area, dose, left, right][metric] = (count, delta, relative, low, high)
    results = []
    for (mode, area, dose, left, right), records in grouped.items():
        if left != "B0" or not right.endswith("Causal"):
            continue
        shuffled = right.rsplit("_", 1)[0].replace("B2", "B3", 1) + "_Shuffled"
        controlled = grouped.get((mode, area, dose, shuffled, right), {})

        def check(key, index, threshold):
            x = records.get(key, (0, None, None, None, None))[index]
            return x is not None and x >= threshold

        supersedes = any(
            controlled.get(key, (0, None, None, None, None))[3] is not None and controlled[key][3] > 0
            for key in ("CC", "MS_SSIM", "SSIM")
        )
        checks = dict(
            MI=check("MI", 2, -2.0),
            FMI=check("FMI", 2, -1.5),
            VIF=check("VIF", 1, 0.0),
            Qabf=check("Qabf", 1, -0.005),
            Nabf=records["Nabf"][1] is not None and records["Nabf"][1] <= 0.0,
            CC=check("CC", 3, 1e-12),
            SCD=check("SCD", 1, 1e-12),
            SSIM_or_MS_SSIM=any(check(key, 3, 1e-12) for key in ("SSIM", "MS_SSIM")),
            correct_beats_shuffled=supersedes,
        )
        results.append(
            dict(
                mode=mode,
                area=area,
                feature_fraction=dose,
                arm=right,
                checks=checks,
                passed=all(checks.values()),
            )
        )
    return results


def substitute(work, ids, pairs, model, device, smoke):
    baseline, panels, cohorts = {}, defaultdict(lambda: defaultdict(dict)), []
    for i, (scene, pair) in enumerate(zip(ids, pairs), 1):
        raw, rows, coverage = scene_substitution(
            scene, pair, model, device, **(dict(areas=(0.1,), doses=(0.05,)) if smoke else {})
        )
        baseline[scene] = raw
        cohorts.extend(coverage)
        for (mode, area, dose, arm), row in rows.items():
            panels[mode, area, dose][arm][scene] = row
        print(f"Substitution {i}/{len(ids)} scene {scene}", flush=True)
    contrasts = list(paired_cases(baseline, panels))
    if work is None:
        print(f"Substitution smoke: {len(contrasts)} comparison rows; {len(panels)} dose panels.")
        if not any(key[0] == "equal_output" for key in panels):
            raise ValueError("No matched output RMS in smoke")
        return

    def raw_rows():
        for scene, (values, *other) in baseline.items():
            yield ("baseline", None, None, "B0", scene, *other, *values[0], *values[1])
        for (mode, area, dose), arms in panels.items():
            for arm, by_scene in arms.items():
                for scene, (values, *other) in by_scene.items():
                    yield (mode, area, dose, arm, scene, *other, *values[0], *values[1])

    write_csv(
        work / "scene_scores.csv",
        (
            "mode",
            "area",
            "feature_fraction",
            "arm",
            "scene",
            "output_rms",
            "protected_output_rms",
            "feature_rms",
            *FIELDS,
        ),
        raw_rows(),
    )
    write_csv(
        work / "dose_and_mask_coverage.csv",
        (
            "scene",
            "area",
            "feature_fraction",
            "status",
            "valid_pixels",
            "support",
            "iou",
            "precision",
            "recall",
            "target_feature_rms",
            "target_output_rms",
        ),
        cohorts,
    )
    write_csv(
        work / "paired_comparison.csv",
        (
            "mode",
            "area",
            "feature_fraction",
            "control",
            "candidate",
            "metric",
            "common_count",
            "control_mean",
            "candidate_mean",
            "delta",
            "relative_pct",
            "ci_low",
            "ci_high",
        ),
        contrasts,
    )
    write_json(
        work / "screening.json",
        dict(
            causal_candidates=substitution_screen(contrasts),
            q_abf_max_decline=0.005,
            historical_addition=HISTORICAL_ADDITION.as_posix(),
            historical_addition_sha256=sha256_file(HISTORICAL_ADDITION),
            historical_addition_usage="context_only_unequal_protocol",
        ),
    )


def main():
    os.chdir(SCRIPT.parent)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=(*STAGE_SOURCES, "all"))
    parser.add_argument("--cohort", choices=("val32", "val200", "fixed4"), default="val32")
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--roi-manifest", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.roi_manifest and args.stage not in ("relation", "all"):
        parser.error("--roi-manifest is used only for the relation stage")
    roi = args.roi_manifest
    if roi and args.smoke:
        parser.error("Use the locked cohort when supplying ROIs")
    ids, pairs, record = lock(args.cohort)
    device = cuda_device(args.device)
    stages = tuple(STAGE_SOURCES) if args.stage == "all" else (args.stage,)
    if args.smoke:
        ids, pairs = ids[:1], pairs[:1]
    model = None
    for stage in stages:
        tag = f"{stage}_{args.cohort}"
        stage_record = dict(record, stage=stage, training_updates=0)
        if stage == "substitute":
            stage_record.update(areas=list(AREAS), feature_rms_fractions=list(DOSES))
        if stage == "relation":
            stage_record.update(
                grid="historical_half_resolution_haar",
                radii=[1, 2],
                shifts=[0, 1, 2, 3],
                gaussian_sigmas=[1, 2],
                margin_top_second=0.01,
                margin_top_median=0.02,
            )
        if roi is not None and stage == "relation":
            stage_record["roi_manifest_sha256"] = sha256_file(roi)
            tag += f"_roi_{stage_record['roi_manifest_sha256'][:12]}"
        directory = ROOT / tag
        if not args.smoke and cached_report(directory, stage_record):
            if stage == "audit":
                register_results(directory, read_json(directory / "run_metadata.json"))
            continue
        if model is None:
            model = model_from(record, device)
        work = None if args.smoke else pending(directory)
        if stage == "audit":
            metrics = audit(work, ids, pairs, model, device, args.smoke)
            stage_record.update(
                group=f"QXS-E2-FROZEN-MECHANISMS-V1-{tag}",
                metrics=metrics,
                checkpoint_records={
                    "Optical-Base-E2-E16": {key: record[key] for key in ("checkpoint", "checkpoint_sha256")}
                },
            )
        elif stage == "decoder":
            decoder(work, ids, pairs, model, device, args.smoke)
        elif stage == "relation":
            relation(work, ids, pairs, model, device, args.smoke, roi)
        else:
            substitute(work, ids, pairs, model, device, args.smoke)
        if work is not None:
            publish(directory, work, stage_record, (*SOURCES, *STAGE_SOURCES[stage]), ids)
            if stage == "audit":
                register_results(directory, read_json(directory / "run_metadata.json"))


if __name__ == "__main__":
    main()
