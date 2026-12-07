"""Run corrected relation diagnostics and group-locked Decoder interventions."""

import argparse
import csv
import os
from collections import Counter
from pathlib import Path

import numpy as np

from e2_dcr_v32_full_evaluation import baseline_coverage, ms_finite, read_scores
from e2_frozen_decoder_interventions import ALPHAS, ARMS, BASELINE, EDGE_FIELDS, SITES, evaluate_scene
from e2_frozen_mechanism_inputs import ROOT as ARCHIVE, cached_report, lock, model_from, publish
from e2_frozen_relation_v2 import scene_relationship_v2
from run_e2_aspr_pilot import summarize, write_csv
from run_e2_frozen_mechanisms import DISPLACEMENT, read_rois, relationship_summary, score_rois
from run_e2_drpr_pilot import register_many_safely
from run_e2_iccr_screen import PAIR_FIELDS
from run_e2_iccr_validation import cuda_device
from run_e2_mcrl_pilot import pending
from run_qxs_reference_test1000 import read_json, write_json
from train_direct_fusion import sha256_file

SCRIPT = Path(__file__).resolve()
ROOT = Path("test_result/e2_frozen_mechanisms_v2")
ROI_DEFAULT = Path("configs/e2_val32_visual_rois_v1.json")
AUDIT = ARCHIVE / "audit_val32"
DECODER_DIAGNOSIS = ARCHIVE / "decoder_val32"
MATURE = "Optical-Base-E2-E16"
GROUP = "QXS-E2-FROZEN-DECODER-INTERVENTIONS-V2"
SAR, OPTICAL = "sar_similarity_dominant", "optical_similarity_dominant"
SOURCES = (
    SCRIPT.name,
    "e2_frozen_mechanism_inputs.py",
    "e2_base_anchor.py",
    "direct_fusion.py",
    "net.py",
    "lwpd.py",
    "run_e2_frozen_mechanisms.py",
    "run_e2_iccr_screen.py",
    "utils/fusion_metrics.py",
    "utils/reference_metrics.py",
    "utils/Evaluator.py",
)
STAGE_SOURCES = {
    "relation": ("e2_frozen_relation_v2.py", "e2_frozen_relation_evidence.py", "e2_local_correspondence.py"),
    "decoder": (
        "e2_frozen_decoder_interventions.py",
        "e2_frozen_decoder_response.py",
        "diagnose_fcsr_decoder.py",
    ),
}


def read_rows(file):
    with file.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def original_archive(directory, inputs, ids, names):
    metadata = read_json(directory / "run_metadata.json")
    if metadata["scene_ids"] != ids:
        raise ValueError(f"Frozen archive has a different scene order: {directory}")
    for key in (
        "checkpoint",
        "checkpoint_sha256",
        "split_manifest_sha256",
        "metric_profile",
        "output_policy",
        "inference_precision",
        "boundary_dilation",
    ):
        if metadata[key] != inputs[key]:
            raise ValueError(f"Frozen archive has a different {key}: {directory}")
    paths = []
    for name in names:
        p = directory / name
        if sha256_file(p) != metadata["artifact_sha256"][name]:
            raise ValueError(f"Frozen archive source changed: {p}")
        paths.append(p)
    return [directory / "run_metadata.json", *paths]


def fixed_groups(ids, inputs):
    names = (f"{MATURE}/metrics.csv", f"{MATURE}/diagnostics.csv")
    sources = original_archive(AUDIT, inputs, ids, names)
    sources.extend(original_archive(DECODER_DIAGNOSIS, inputs, ids, ("source_reconstruction.csv",)))
    group_members, scores, edges = [], read_scores(AUDIT, (MATURE,), ids)[MATURE], {}
    for row in read_rows(DECODER_DIAGNOSIS / "source_reconstruction.csv"):
        key = row["scene"], row["source"]
        if key in edges:
            raise ValueError(f"Duplicate archived source-edge row: {key}")
        value = row["fused_edge_transfer"]
        edges[key] = float(value) if value else None
    for scene, score in zip(ids, scores):
        split = dict(zip(PAIR_FIELDS, score[1]))
        optical, sar = split["SSIM_O"], split["SSIM_S"]
        if not np.isfinite((optical, sar)).all() or optical == sar:
            raise ValueError(f"Missing or tied baseline source SSIM: {scene}")
        group_members.append((scene, SAR if sar > optical else OPTICAL, optical, sar))
    if Counter(row[1] for row in group_members) != {SAR: 22, OPTICAL: 10}:
        raise ValueError("Archived SSIM grouping must reproduce the original 22/10 split")
    baseline = {
        scene: (quality, (*source, edges[scene, "O"], edges[scene, "S"]), ())
        for scene, (quality, source, _) in zip(ids, scores)
    }
    return group_members, baseline, sources


def run_decoder(work, ids, pairs, model, device, original, members, smoke):
    groups = {scene: group for scene, group, _, _ in members}
    results = {BASELINE: {scene: original[scene] for scene in ids}, **{arm: {} for arm in ARMS}}
    input_stats = []
    for index, (scene, pair) in enumerate(zip(ids, pairs), 1):
        new, stats = evaluate_scene(pair, model, device, smoke=smoke)
        if smoke:
            original_row = new.pop(BASELINE)
            for actual, saved in zip(original_row[:2], original[scene][:2]):
                np.testing.assert_allclose(
                    np.asarray(actual, dtype=float),
                    np.asarray(saved, dtype=float),
                    rtol=1e-5,
                    atol=1e-6,
                    equal_nan=True,
                )
        for arm, row in new.items():
            results[arm][scene] = row
        input_stats.append(dict(scene=scene, group=groups[scene], **stats))
        print(f"Grouped Decoder {index}/{len(ids)} scene {scene} ({groups[scene]})", flush=True)
    if work is None:
        print(f"Decoder smoke: reproduced 22/10 assignment, alpha=1 identity, {len(ARMS)} interventions.")
        return
    write_csv(work / "frozen_groups.csv", ("scene", "group", "baseline_ssim_O", "baseline_ssim_S"), members)
    write_csv(work / "input_statistics.csv", tuple(input_stats[0]), (row.values() for row in input_stats))
    stat_fields = tuple(key for key in input_stats[0] if key not in ("scene", "group"))
    write_csv(
        work / "input_group_summary.csv",
        ("group", "scene_count", "field", "mean", "median"),
        (
            (group, len(values), key, float(np.mean(values)), float(np.median(values)))
            for group in (SAR, OPTICAL)
            for key in stat_fields
            for values in ([row[key] for row in input_stats if row["group"] == group],)
        ),
    )
    summaries = {}
    for group in (SAR, OPTICAL):
        scene_ids = [scene for scene, name, _, _ in members if name == group]
        folder = work / group
        for arm in results:
            (folder / arm).mkdir(parents=True)
        rows = {arm: [scores[scene] for scene in scene_ids] for arm, scores in results.items()}
        metrics = summarize(
            folder,
            scene_ids,
            rows,
            [(BASELINE, arm) for arm in ARMS],
            diagnostic_fields=(),
            source_metrics=(*PAIR_FIELDS, *EDGE_FIELDS),
        )
        fixed = {
            field: [scene for scene, keep in zip(scene_ids, flags) if keep]
            for field, flags in ms_finite(rows[BASELINE]).items()
        }
        write_json(folder / "newly_invalid_ms_ssim.json", baseline_coverage(scene_ids, fixed, rows))
        summaries[group] = dict(scene_ids=scene_ids, metrics=metrics)
    return summaries


def register_groups(directory, record):
    provenance = {
        key: record[key]
        for key in (
            "checkpoint",
            "checkpoint_sha256",
            "split_manifest",
            "split_manifest_sha256",
            "metric_profile",
            "output_policy",
        )
    }
    meta = (directory / "run_metadata.json").as_posix()
    entries = []
    for name, panel in record["decoder_groups"].items():
        group = f"{GROUP}-{name}"
        for arm, metrics in panel["metrics"].items():
            folder = directory / name / arm
            file = (folder / "metrics.csv").as_posix()
            entries.append(
                dict(
                    id=f"{group}-{arm}",
                    comparable_group=group,
                    dataset="QXS-SAROPT",
                    split="val",
                    offset=0,
                    task="fusion",
                    status="diagnostic_fixed_subset",
                    method=arm,
                    sample_count=len(panel["scene_ids"]),
                    selected_scene_ids=panel["scene_ids"],
                    result_dir=folder.as_posix(),
                    metadata_path=meta,
                    raw_metrics=file,
                    **provenance,
                    metrics=metrics,
                    metric_source=dict(
                        type="csv_row", path=file, match={"image": "mean"}, columns={k: k for k in metrics}
                    ),
                )
            )
    register_many_safely(entries)


def run_relation(work, ids, pairs, model, device, rois, smoke):
    relations, evidence, energy, labels = [], [], [], []
    for index, (scene, pair) in enumerate(zip(ids, pairs), 1):
        rows, maps, mask, bands = scene_relationship_v2(scene, pair, model, device)
        relations.extend(rows)
        energy.extend(bands)
        labels.extend(score_rois(scene, rois.get(scene, ()), maps, mask))
        for name, values in maps.items():
            measured = values[mask].cpu().numpy()
            quantiles = np.quantile(measured, (0.1, 0.5, 0.9)).tolist() if len(measured) else [None] * 3
            evidence.append((scene, name, len(measured), *quantiles))
        print(f"Relation v2 {index}/{len(ids)} scene {scene}", flush=True)
    if work is None:
        assert all(row[-1] > 1e-8 for row in energy if row[2:4] == ("descriptor", "weight"))
        assert any(row[4] == "R3b_raw" and row[6] > 0 for row in relations)
        print(
            f"Relation smoke: {len(energy)} energy records, {len(relations)} displacement rows, {len(labels)} ROI rows."
        )
        return
    write_csv(work / "synthetic_displacement.csv", DISPLACEMENT, relations)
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
        relationship_summary(relations),
    )
    write_csv(work / "evidence_distribution.csv", ("scene", "arm", "support", "p10", "p50", "p90"), evidence)
    write_csv(work / "feature_subband_energy.csv", ("scene", "source", "domain", "feature", "rms"), energy)
    write_csv(
        work / "roi_evidence.csv",
        ("scene", "arm", "label", "pixels", "mean_score_or_auroc", "top20_fraction_or_fisher"),
        labels,
    )
    write_json(
        work / "roi_status.json",
        dict(
            annotated_scenes=sorted(rois),
            observations=len(labels),
            status="visual_weak_labels" if labels else "no_labelled_roi_observations",
            roi_count=sum(len(x) for x in rois.values()),
        ),
    )


def main():
    os.chdir(SCRIPT.parent)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", default="all", choices=("all", "relation", "decoder"))
    parser.add_argument("--device", default="cuda", choices=("cuda",))
    parser.add_argument("--roi-manifest", type=Path, default=ROI_DEFAULT)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    ids, pairs, inputs = lock("val32")
    device = cuda_device(args.device)
    stages = tuple(STAGE_SOURCES) if args.stage == "all" else (args.stage,)
    model = None
    for stage in stages:
        tag = stage + "_val32"
        record = dict(inputs, stage=stage, training_updates=0)
        sources = ()
        if stage == "relation":
            roi_sha = sha256_file(args.roi_manifest)
            if args.roi_manifest.resolve() != ROI_DEFAULT.resolve():
                tag += f"_roi_{roi_sha[:12]}"
            record.update(
                geometry_input="pre_LWPD_shared",
                historic_matcher_input="LWPD_Detail_Haar_high",
                roi_manifest=args.roi_manifest.as_posix(),
                roi_manifest_sha256=roi_sha,
            )
        else:
            members, original, sources = fixed_groups(ids, inputs)
            record.update(
                group_rule="strict archived fused source SSIM comparison",
                sites=SITES,
                alphas=list(ALPHAS),
                archive_sha256={path.as_posix(): sha256_file(path) for path in sources},
            )
            # JSON arrays and the live config must have the same canonical representation.
            record["sites"] = {name: [list(site) for site in sites] for name, sites in SITES.items()}
        directory = ROOT / tag
        if not args.smoke and cached_report(directory, record):
            if stage == "decoder":
                register_groups(directory, read_json(directory / "run_metadata.json"))
            continue
        if model is None:
            model = model_from(inputs, device)
        work = None if args.smoke else pending(directory)
        chosen_ids, chosen_pairs = (ids[:1], pairs[:1]) if args.smoke else (ids, pairs)
        if stage == "relation":
            rois = read_rois(args.roi_manifest, ids)
            run_relation(work, chosen_ids, chosen_pairs, model, device, rois, args.smoke)
        else:
            result = run_decoder(work, chosen_ids, chosen_pairs, model, device, original, members, args.smoke)
            if not args.smoke:
                record["decoder_groups"] = result
        if work is not None:
            publish(directory, work, record, (*SOURCES, *STAGE_SOURCES[stage]), ids)
            if stage == "decoder":
                register_groups(directory, record)


if __name__ == "__main__":
    main()
