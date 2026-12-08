"""Run P1-B, P2-B and P3-B without updating model weights."""

import argparse
import csv
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from e2_followup_source_gradients import TERMS, term_gradients
from e2_frozen_mechanism_inputs import cached_report, lock, model_from, publish
from e2_frozen_source_gradients import objective_from_checkpoint
from e2_post_followup_interventions import (
    DOSES,
    SAR_FRACTION,
    SHARED_ARMS,
    optical_arm,
    optical_probe,
    sar_probe,
)
from rjrf_evaluation import confidence_interval
from run_e2_aspr_pilot import write_csv
from run_e2_iccr_validation import cuda_device
from run_e2_lmdm_d3r_diagnostics import EVALUATION_FIELDS, RIDGE_FIT, ROOT as ARCHIVE, statistic
from run_e2_mcrl_pilot import pending
from run_qxs_reference_test1000 import read_json
from train_direct_fusion import sha256_file

SCRIPT = Path(__file__).resolve()
ROOT = Path("test_result/e2_frozen_lmdm_d3r_v2")
STAGES = ("P1-B", "P2-B", "P3-B")
DIAGNOSTICS = (
    "actual_input_rms",
    "output_rms",
    "edge_delta_O",
    "edge_delta_S",
    "response_cosine_O",
    "response_cosine_S",
    "sar_texture_highpass_rms_change",
    "peak_input",
)
SOURCE_FILES = (
    SCRIPT.name,
    "e2_frozen_mechanism_inputs.py",
    "direct_fusion.py",
    "e2_base_anchor.py",
    "lwpd.py",
    "net.py",
)
INTERVENTION_FILES = (
    "e2_post_followup_interventions.py",
    "e2_lmdm_frozen_probe.py",
    "diagnose_fcsr_decoder.py",
    "e2_d3r_frozen_probe.py",
    "e2_substitution_probe.py",
    "run_e2_iccr_screen.py",
    "run_dcfd_frozen.py",
    "utils/reference_metrics.py",
    "utils/Evaluator.py",
)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def number(row, key):
    return float(row[key]) if row[key] else None


def archived_arms(stage, protocol, ids):
    is_optical = stage == "P1-B"
    old = ARCHIVE / ("p1_val32" if is_optical else "p2_val32")
    meta = read_json(old / "run_metadata.json")
    for field in (
        "checkpoint_sha256",
        "split_manifest_sha256",
        "inference_precision",
        "metric_profile",
        "output_policy",
        "boundary_dilation",
    ):
        if meta[field] != protocol[field]:
            raise ValueError(f"Reference protocol changed: {field}")
    if meta["scene_ids"] != ids or meta["input_dose_fraction"] != 0.03 or meta["decoder_sites"]["Post"] != 4:
        raise ValueError("Historical Post interventions use a different cohort or dose")
    files = {name: sha256_file(old / name) for name in ("scene_scores.csv", "internal_dose.csv")}
    if any(meta["artifact_sha256"][name] != h for name, h in files.items()):
        raise ValueError("Archived Post scores or diagnostics changed")
    aliases = {"Baseline": "Baseline"}
    if is_optical:
        aliases.update({f"Post-O-{kind}": optical_arm(0.030, kind) for kind in ("source", "shuffled")})
    else:
        aliases.update(
            {"Post-S_scatter-source": SHARED_ARMS[3], "Post-S_texture_control-source": SHARED_ARMS[4]}
        )
    scores = {
        (r["scene"], aliases[r["arm"]]): tuple(number(r, k) for k in EVALUATION_FIELDS)
        for r in rows(old / "scene_scores.csv")
        if r["arm"] in aliases
    }
    diagnostics = {
        (r["scene"], aliases[r["arm"]]): (number(r, "target_rms"), *(number(r, k) for k in DIAGNOSTICS))
        for r in rows(old / "internal_dose.csv")
        if r["arm"] in aliases
    }
    present = {scene for scene, name in scores if name == "Baseline"}
    if present != set(ids) or any(scene not in present for scene, _ in scores):
        raise ValueError("Unexpected archived score coverage")
    return (
        scores,
        diagnostics,
        meta,
        {
            **{(old / name).as_posix(): h for name, h in files.items()},
            (old / "run_metadata.json").as_posix(): sha256_file(old / "run_metadata.json"),
        },
    )


def ridge_from_archive(meta, device):
    file = RIDGE_FIT / "fit.json"
    digest = sha256_file(file)
    if meta["ridge_fit_sha256"] != digest:
        raise ValueError("The archived Ridge predictor changed")
    archive = read_json(file)
    protocol = archive["protocol"]
    if protocol["checkpoint_sha256"] != meta["checkpoint_sha256"] or (
        sha256_file(Path(protocol["train_manifest"])) != protocol["train_manifest_sha256"]
    ):
        raise ValueError("Ridge fit refers to a different checkpoint or split")
    sets = read_json(Path(protocol["train_manifest"]))["splits"]
    ids = [scene for scene, n in archive["scene_samples"] if n > 0]
    if not set(ids).issubset(sets["train"]) or set(ids) & set(meta["scene_ids"]):
        raise ValueError("Ridge fit overlaps evaluation scenes")
    w, b = (torch.tensor(archive[key], dtype=torch.float32, device=device) for key in ("coefficients", "bias"))
    if not (torch.isfinite(w).all() and torch.isfinite(b).all()):
        raise ValueError("Invalid archived Ridge head")
    return w, b, {file.as_posix(): digest}


def flattened(score):
    return (*score[0], *score[1])


def interventions(stage, directory, protocol, ids, pairs, model, device, smoke):
    scores, diagnostics, meta, provenance = archived_arms(stage, protocol, ids)
    if stage == "P2-B":
        slopes, bias, extra = ridge_from_archive(meta, device)
        provenance.update(extra)
    record = dict(protocol, stage=stage, training_updates=0, tap="Post", reference_sha256=provenance)
    if stage == "P1-B":
        record["fractions"] = list(DOSES)
        names = ("Baseline", *(optical_arm(d, k) for d in DOSES for k in ("source", "shuffled")))
        contrasts = [("Baseline", name) for name in names[1:]]
        contrasts.extend((optical_arm(d, "shuffled"), optical_arm(d, "source")) for d in DOSES)
        contrasts.extend((optical_arm(0.03, "source"), optical_arm(d, "source")) for d in DOSES[:-1])
    else:
        record["fraction"] = SAR_FRACTION
        names = SHARED_ARMS
        contrasts = [("Baseline", name) for name in names[1:]] + [(names[1], names[2]), (names[4], names[3])]
    if not smoke and cached_report(directory, record):
        return
    subset = (ids[:1], pairs[:1]) if smoke else (ids, pairs)
    for i, (scene, pair) in enumerate(zip(*subset), 1):
        if stage == "P1-B":
            fresh = optical_probe(pair, model, device, 42 + i, replay_anchors=smoke)
            anchors = (optical_arm(0.03, "source"), optical_arm(0.03, "shuffled"))
        else:
            fresh = sar_probe(pair, model, device, slopes, bias, replay_anchors=smoke)
            anchors = SHARED_ARMS[3:]
        for arm, (dose, quality, stats) in fresh.items():
            if abs(dose - stats[0]) > max(1e-7, dose * 1e-4):
                raise ValueError(f"Input dose changed: {scene}/{arm}")
            if arm in anchors:
                np.testing.assert_allclose(
                    np.asarray(flattened(quality), dtype=float),
                    np.asarray(scores[scene, arm], dtype=float),
                    rtol=1e-6,
                    atol=1e-7,
                    equal_nan=True,
                )
                np.testing.assert_allclose(
                    np.asarray((dose, *stats), dtype=float),
                    np.asarray(diagnostics[scene, arm], dtype=float),
                    rtol=1e-5,
                    atol=1e-7,
                    equal_nan=True,
                )
            else:
                scores[scene, arm] = flattened(quality)
                diagnostics[scene, arm] = (dose, *stats)
        if i == 1 or i % 10 == 0 or i == len(subset[0]):
            print(f"{stage} {i}/{len(subset[0])} scene {scene}", flush=True)
    if smoke:
        assert all((ids[0], arm) in scores for arm in names) and all(arm in fresh for arm in anchors)
        print(f"{stage} smoke: {len(fresh)} interventions with matched dose and exact archived scores.")
        return
    work = pending(directory)
    write_csv(
        work / "scene_scores.csv",
        ("scene", "arm", *EVALUATION_FIELDS),
        ((i, a, *row) for (i, a), row in scores.items()),
    )
    write_csv(
        work / "internal_dose.csv",
        ("scene", "arm", "target_rms", *DIAGNOSTICS),
        ((i, a, *row) for (i, a), row in diagnostics.items()),
    )
    joint = [scene for scene in ids if all((scene, name) in scores for name in names)]
    write_csv(
        work / "arm_support.csv",
        ("arm", "scenes", "joint_scenes"),
        ((arm, sum((scene, arm) in scores for scene in ids), len(joint)) for arm in names),
    )

    def pairs_out():
        for j, key in enumerate(EVALUATION_FIELDS):
            data = {arm: np.asarray([scores[scene, arm][j] for scene in joint], dtype=float) for arm in names}
            finite = np.isfinite(np.stack(tuple(data.values()))).all(0)
            for a, b in contrasts:
                yield (a, b, *statistic(key, data, finite, a, b))
        for metric in (
            "output_rms",
            "edge_delta_O",
            "edge_delta_S",
            "response_cosine_O",
            "response_cosine_S",
            "sar_texture_highpass_rms_change",
        ):
            if stage == "P1-B" and metric == "sar_texture_highpass_rms_change":
                continue
            include_baseline = metric in (
                "output_rms",
                "edge_delta_O",
                "edge_delta_S",
                "sar_texture_highpass_rms_change",
            )
            names_with_value = names if include_baseline else names[1:]
            field = DIAGNOSTICS.index(metric) + 1
            data = {
                name: np.asarray(
                    [0.0 if name == "Baseline" else diagnostics[scene, name][field] for scene in joint],
                    dtype=float,
                )
                for name in names_with_value
            }
            finite = np.isfinite(np.stack(tuple(data.values()))).all(0)
            for a, b in contrasts:
                if a in data and b in data:
                    yield (a, b, *statistic(metric, data, finite, a, b))

    write_csv(
        work / "paired_comparison.csv",
        (
            "control",
            "candidate",
            "metric",
            "common_count",
            "control_mean",
            "candidate_mean",
            "delta",
            "ci_low",
            "ci_high",
        ),
        pairs_out(),
    )
    publish(directory, work, record, (*SOURCE_FILES, *INTERVENTION_FILES), ids)


def gradient_followup(directory, protocol, ids, pairs, model, device, smoke):
    objective = objective_from_checkpoint(protocol)
    record = dict(protocol, stage="P3-B", training_updates=0, original_objective=objective)
    if not smoke and cached_report(directory, record):
        return
    measured, losses = [], []
    subset = (ids[:1], pairs[:1]) if smoke else (ids, pairs)
    for i, (scene, pair) in enumerate(zip(*subset), 1):
        observations, terms = term_gradients(pair, model, device, objective)
        measured.extend((scene, *row) for row in observations)
        losses.append((scene, *terms))
        if i == 1 or i % 10 == 0 or i == len(subset[0]):
            print(f"P3-B {i}/{len(subset[0])} scene {scene}", flush=True)
    if smoke:
        assert len(measured) == 20 and not any(
            p.requires_grad or p.grad is not None for p in model.parameters()
        )
        print("P3-B smoke: original objective, three subterms, total, and five frozen groups.")
        return
    work = pending(directory)
    write_csv(
        work / "source_gradients.csv",
        ("scene", "term", "group", "norm_O", "norm_S", "cosine_OS", "S_over_O"),
        measured,
    )
    write_csv(
        work / "source_loss_terms.csv",
        ("scene", *(f"{term}_{source}" for source in ("O", "S") for term in TERMS)),
        losses,
    )
    by_group = defaultdict(list)
    for _, term, group, *values in measured:
        by_group[term, group].append(values)

    def group_summary():
        for (term, group), values in by_group.items():
            cosine = np.asarray([r[2] for r in values if r[2] is not None])
            ratios = np.asarray([r[3] for r in values if r[3] is not None])
            ci = confidence_interval(cosine)
            norms = np.asarray([r[:2] for r in values])
            yield (
                term,
                group,
                len(values),
                len(cosine),
                *np.median(norms, axis=0).tolist(),
                float(cosine.mean()) if len(cosine) else None,
                *(ci or (None, None)),
                float((cosine < 0.0).mean()) if len(cosine) else None,
                float(np.median(ratios)) if len(ratios) else None,
            )

    write_csv(
        work / "gradient_summary.csv",
        (
            "term",
            "group",
            "scenes",
            "cosine_scenes",
            "median_norm_O",
            "median_norm_S",
            "mean_cosine",
            "ci_low",
            "ci_high",
            "negative_cosine_fraction",
            "median_S_over_O",
        ),
        group_summary(),
    )
    publish(
        directory,
        work,
        record,
        (
            *SOURCE_FILES,
            "e2_followup_source_gradients.py",
            "e2_frozen_source_gradients.py",
            "train_direct_fusion.py",
            "train_lwpd.py",
            "utils/legacy_dssim.py",
        ),
        ids,
    )


def main():
    os.chdir(SCRIPT.parent)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", default="all", choices=("all", *STAGES))
    parser.add_argument("--device", default="cuda", choices=("cuda",))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    stages = STAGES if args.stage == "all" else (args.stage,)
    device = cuda_device(args.device)
    model = None
    for stage in stages:
        cohort = "val200" if stage == "P3-B" else "val32"
        ids, pairs, protocol = lock(cohort)
        if model is None:
            model = model_from(protocol, device)
        directory = ROOT / f"{stage.lower()}_{cohort}"
        if stage == "P3-B":
            gradient_followup(directory, protocol, ids, pairs, model, device, args.smoke)
        else:
            interventions(stage, directory, protocol, ids, pairs, model, device, args.smoke)


if __name__ == "__main__":
    main()
