"""Replay the frozen reverse GDFN policy and verify all four val800 arms."""

import argparse
import os
from pathlib import Path

import cv2
import numpy as np
import torch

from e2_dcr_v32_full_evaluation import baseline_coverage, ms_finite, read_scores
from e2_frozen_conditional_readout import ADAPTIVE_FEATURE, FIXED_ALPHA, classify
from e2_frozen_decoder_interventions import SITES, decode, residual_scale
from e2_frozen_mechanism_inputs import DATA, VAL800, cached_report, inputs, lock, model_from, publish
from run_dcfd_frozen import quantize
from run_e2_aspr_pilot import summarize, write_csv
from run_e2_dcr_v32_full import register_results
from run_e2_frozen_conditional_readout import FREEZE, READOUT
from run_e2_frozen_followup import read_rows
from run_e2_iccr_screen import PAIR_FIELDS, score
from run_e2_iccr_validation import cuda_device
from run_e2_mcrl_pilot import pending
from run_qxs_reference_test1000 import read_json, write_json
from train_direct_fusion import sha256_file
from utils.dataset_os import manifest_pairs

SCRIPT = Path(__file__).resolve()
OUTPUT = Path("test_result/e2_frozen_mechanisms_v4/reverse_readout_val800")
GROUP = "QXS-OPTICAL-BASE-E2-B1-GDFN-REVERSE-REPLAY-V1-VAL800"
REVERSE = "ReverseAdaptive"
CONTROLS = ("Baseline", "Fixed075", "Adaptive")
ARMS = (*CONTROLS, REVERSE)
GATE = "optical_gate_mean"
SOURCES = (
    SCRIPT.name,
    "e2_frozen_mechanism_inputs.py",
    "e2_frozen_conditional_readout.py",
    "e2_frozen_decoder_interventions.py",
    "e2_base_anchor.py",
    "direct_fusion.py",
    "lwpd.py",
    "net.py",
    "run_e2_iccr_screen.py",
    "run_dcfd_frozen.py",
    "utils/fusion_metrics.py",
    "utils/reference_metrics.py",
    "utils/Evaluator.py",
)


def locked_archive(record, development_ids):
    meta_file = READOUT / "run_metadata.json"
    rule_file = FREEZE / "rule.json"
    meta, rules = read_json(meta_file), read_json(rule_file)
    for field in (
        "checkpoint",
        "checkpoint_sha256",
        "metric_profile",
        "output_policy",
        "inference_precision",
        "boundary_dilation",
    ):
        if meta[field] != record[field]:
            raise ValueError(f"Archived val800 differs in {field}")
    if (
        sha256_file(rule_file) != meta["readout_rule_sha256"]
        or rules["development_scene_ids"] != development_ids
        or rules["checkpoint_sha256"] != record["checkpoint_sha256"]
    ):
        raise ValueError("The frozen val32 policy differs from the archived readout")
    paths = ["input_predictions.csv", "readout_rule.json"]
    paths.extend(f"{name}/{file}" for name in CONTROLS for file in ("metrics.csv", "diagnostics.csv"))
    for name in paths:
        if sha256_file(READOUT / name) != meta["artifact_sha256"][name]:
            raise ValueError(f"Archived comparison changed: {name}")
    if read_json(READOUT / "readout_rule.json") != rules:
        raise ValueError("The archived policy copy differs from the freeze record")
    gate_rule = rules["classifier"][GATE]
    if (
        rules["adaptive_feature"] != ADAPTIVE_FEATURE
        or gate_rule["orientation"] != 1
        or round(gate_rule["threshold"], 5) != 0.65539
        or (rules["alpha_predicted_sar"], rules["alpha_predicted_optical"]) != (FIXED_ALPHA, 1.0)
    ):
        raise ValueError("Unexpected frozen forward or reverse policy")
    manifest = read_json(VAL800)
    ids = manifest["splits"]["val"]
    if (meta["scene_ids"], meta["split_manifest_sha256"]) != (ids, sha256_file(VAL800)):
        raise ValueError("Unexpected archived val800 scene sequence")
    if len(ids) != 800 or len(set(ids)) != 800 or set(ids) & set(development_ids):
        raise ValueError("Unexpected cohort size or development scene overlap")
    old = read_rows(READOUT / "input_predictions.csv")
    if [row["scene"] for row in old] != ids:
        raise ValueError("Unexpected archived selector scene sequence")
    references = read_scores(READOUT, CONTROLS, ids)
    sources = [meta_file, rule_file, *(READOUT / name for name in paths)]
    return ids, rules, old, references, {path.as_posix(): sha256_file(path) for path in sources}


def selected_sources(detail, gate, rules):
    classifier = rules["classifier"]
    forward = "Baseline" if classify(detail, classifier[ADAPTIVE_FEATURE]) else "Fixed075"
    reverse = "Fixed075" if classify(gate, classifier[GATE]) else "Baseline"
    return forward, reverse


def verify_values(replayed, archived):
    errors = []
    for fresh, previous in zip(replayed[:2], archived[:2]):
        current = np.asarray(fresh, dtype=float)
        cached = np.asarray(previous, dtype=float)
        np.testing.assert_allclose(current, cached, rtol=1e-6, atol=1e-7, equal_nan=True)
        both = np.isfinite(current) & np.isfinite(cached)
        errors.append(float(np.max(np.abs(current[both] - cached[both]))) if both.any() else 0.0)
    return errors


@torch.inference_mode()
def scene_outputs(pair, model, device, rules):
    optical, sar, _, opt8, sar8 = inputs(pair, device)
    encoded, diagnostics = model.encode_pair(optical, sar, return_diagnostics=True)
    detail = float(encoded[1].float().square().mean().sqrt())
    gate = float(diagnostics["optical_gates"].float().mean())
    forward, reverse = selected_sources(detail, gate, rules)
    base, fused_detail = model.fuse_features(*encoded)
    original = decode(model.decoder, base, fused_detail)
    with residual_scale(model.decoder, SITES["B1_GDFN"], FIXED_ALPHA):
        fixed = decode(model.decoder, base, fused_detail)
    rendered = {"Baseline": quantize(original), "Fixed075": quantize(fixed)}
    measures = {name: score(image, opt8, sar8) for name, image in rendered.items()}
    rendered.update(Adaptive=rendered[forward], ReverseAdaptive=rendered[reverse])
    measures.update(Adaptive=measures[forward], ReverseAdaptive=measures[reverse])
    return rendered, measures, detail, gate, forward, reverse


def evaluate(ids, pairs, model, device, rules, old, references, work):
    results = {arm: [] for arm in ARMS}
    selectors, replayed = [], []
    for index, (scene, pair, record) in enumerate(zip(ids, pairs, old), 1):
        images, metrics, detail, gate, forward, reverse = scene_outputs(pair, model, device, rules)
        val32_rules = rules["classifier"]
        archived_forward, archived_reverse = selected_sources(
            float(record[ADAPTIVE_FEATURE]), float(record[GATE]), rules
        )
        expected_alpha = FIXED_ALPHA if forward == "Fixed075" else 1.0
        if (forward, reverse) != (archived_forward, archived_reverse) or expected_alpha != float(
            record["adaptive_alpha"]
        ):
            raise ValueError(f"Replayed selector differs on scene {scene}")
        old_values = (float(record[ADAPTIVE_FEATURE]), float(record[GATE]))
        np.testing.assert_allclose((detail, gate), old_values, rtol=1e-6, atol=1e-7)
        reverse_alpha = FIXED_ALPHA if reverse == "Fixed075" else 1.0
        selectors.append((scene, detail, gate, val32_rules[GATE]["threshold"], expected_alpha, reverse_alpha))
        for name in ARMS:
            archived_name = reverse if name == REVERSE else name
            metric_error, split_error = verify_values(metrics[name], references[archived_name][index - 1])
            replayed.append((scene, name, archived_name, metric_error, split_error))
            results[name].append(metrics[name])
            if work is not None:
                path = work / name / "gray" / f"{scene}.png"
                if not cv2.imwrite(str(path), images[name]):
                    raise OSError(path)
        if index == 1 or index % 50 == 0 or index == len(pairs):
            print(f"Reverse readout replay {index}/{len(pairs)}", flush=True)
    return results, selectors, replayed


def register_existing(record, sources):
    if not cached_report(OUTPUT, record):
        return False
    meta = read_json(OUTPUT / "run_metadata.json")
    if meta["replay_sources_sha256"] != sources:
        raise ValueError("A replay input archive changed")
    register_results(OUTPUT, meta)
    return True


def main():
    os.chdir(SCRIPT.parent)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda", choices=("cuda",))
    parser.add_argument("--smoke", action="store_true", help="Render and verify one scene without archiving")
    args = parser.parse_args()
    development_ids, _, locked = lock("val32")
    ids, rules, old, references, sources = locked_archive(locked, development_ids)
    record = dict(
        locked,
        stage="formal_reverse_readout_replay",
        cohort="val800",
        split_manifest=VAL800.as_posix(),
        split_manifest_sha256=sha256_file(VAL800),
        training_updates=0,
        group=GROUP,
        reused_cohort=True,
        reverse_feature=GATE,
        reverse_rule=rules["classifier"][GATE],
        reverse_alpha_predicted_optical=FIXED_ALPHA,
        reverse_alpha_predicted_sar=1.0,
    )
    if not args.smoke and register_existing(record, sources):
        return
    pairs = manifest_pairs(DATA, VAL800)[0]["val"]
    if [pair[0].stem for pair in pairs] != ids:
        raise ValueError("Frozen pair order changed")
    device = cuda_device(args.device)
    model = model_from(record, device)
    if args.smoke:
        first = 0
        # Exercise a scene on which the reverse policy uses the scaled output.
        first = next(
            (i for i, row in enumerate(old) if classify(float(row[GATE]), rules["classifier"][GATE])), first
        )
        sample_refs = {name: values[first : first + 1] for name, values in references.items()}
        _, rows, _ = evaluate(
            ids[first : first + 1],
            pairs[first : first + 1],
            model,
            device,
            rules,
            old[first : first + 1],
            sample_refs,
            None,
        )
        print(
            f"Smoke scene {rows[0][0]}: four scored arms and archived rows verified. "
            f"Reverse alpha={rows[0][-1]:g}."
        )
        return

    work = pending(OUTPUT)
    for arm in ARMS:
        (work / arm / "gray").mkdir(parents=True)
    results, selectors, replayed = evaluate(ids, pairs, model, device, rules, old, references, work)
    contrasts = [("Baseline", arm) for arm in ARMS[1:]] + [("Fixed075", REVERSE), ("Adaptive", REVERSE)]
    metrics = summarize(work, ids, results, contrasts, diagnostic_fields=(), source_metrics=PAIR_FIELDS)
    fixed = {
        key: [scene for scene, keep in zip(ids, flags) if keep]
        for key, flags in ms_finite(results["Baseline"]).items()
    }
    write_json(work / "newly_invalid_ms_ssim.json", baseline_coverage(ids, fixed, results))
    write_csv(
        work / "selectors.csv",
        (
            "scene",
            "optical_detail_rms",
            "optical_gate_mean",
            "frozen_gate_threshold",
            "adaptive_alpha",
            "reverse_alpha",
        ),
        selectors,
    )
    write_csv(
        work / "archive_replay_check.csv",
        ("scene", "arm", "archived_reference", "max_metric_abs_difference", "max_source_abs_difference"),
        replayed,
    )
    write_json(
        work / "policy_counts.json",
        dict(
            scenes=len(ids),
            reverse_075=sum(row[-1] == FIXED_ALPHA for row in selectors),
            reverse_1=sum(row[-1] == 1.0 for row in selectors),
            selection_basis="frozen_val32_optical_gate_mean",
            evaluation_scope="formal_replay_on_already_inspected_val800",
        ),
    )
    checkpoint = {key: record[key] for key in ("checkpoint", "checkpoint_sha256")}
    record.update(
        metrics=metrics, checkpoint_records=dict.fromkeys(ARMS, checkpoint), replay_sources_sha256=sources
    )
    publish(OUTPUT, work, record, SOURCES, ids)
    register_results(OUTPUT, read_json(OUTPUT / "run_metadata.json"))


if __name__ == "__main__":
    main()
