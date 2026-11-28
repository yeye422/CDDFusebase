"""Audit exact CF1 / DCFD-V1 composition changes on the locked QXS validation split."""

import argparse
from itertools import product
import os
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch

from e2_cfdr import CFDRE2
from e2_dcfd import DCFDE2
from run_dcfd_frozen import (
    EVALUATOR_FILES, IMPROVEMENT, PARENT, PERCENT, RETENTION, ROOT,
    checkpoint, device_identity, frozen_state, quantize, read_checkpoint,
    require_unchanged, screen, source_pair,
)
from run_e2_aspr_pilot import METRICS, summarize, write_csv
from run_e2_matched_no_pac import register_many
from run_qxs_reference_test1000 import DATA, MANIFEST, read_json, write_json
from test_OS import evaluate
from train_direct_fusion import sha256_file
from utils.dataset_os import manifest_pairs
from utils.fusion_metrics import DEFAULT_PROFILE


OFFSET, COUNT = 200, 200
OUTPUT = Path("test_result/e2_dpca_v1/val200/offset200")
GROUP = "QXS-DPCA-V1-CF1-E04-DCFD-E04-VAL200-OFFSET200-REF-FMI"
ARMS = {f"a{int(a * 10):02d}_b{int(b * 10):02d}": (a, b)
        for a, b in product((0., .5, 1.), repeat=2)}
CF1, BASE, DETAIL, DCFD = "a00_b00", "a10_b00", "a00_b10", "a10_b10"
CONTRASTS = [(CF1, arm) for arm in ARMS if arm != CF1] + [(BASE, DCFD), (DETAIL, DCFD)]
GOALS = (*IMPROVEMENT, *RETENTION, "Nabf")
BOOTSTRAP_SEED, BOOTSTRAP_SAMPLES = 42, 2000
CLIPPING = ("below_zero_fraction", "above_one_fraction", "clipped_fraction", "clamp_mae", "clamp_rms")
ENERGY = ("delta_base_rms", "delta_detail_rms", "delta_raw_rms", "delta_clamped_rms",
          "base_mean_square", "detail_mean_square", "twice_mean_product", "raw_mean_square",
          "energy_identity_error", "cosine")


def load_models(protocol, device):
    parent = torch.load(PARENT, map_location="cpu", weights_only=True)
    student, teacher = DCFDE2.initialized(parent)
    frozen = frozen_state(student)
    saved = read_checkpoint(4, protocol["training_config_sha256"])
    student.load_state_dict(saved["model"], strict=True)
    require_unchanged(frozen, student)
    return tuple(module.requires_grad_(False).eval().to(device=device, dtype=torch.float32)
                 for module in (student, teacher))


def compose(control, candidate, alpha, beta):
    base = torch.lerp(control.base, candidate.base, alpha) if alpha == .5 else (candidate if alpha else control).base
    detail = torch.lerp(control.detail, candidate.detail, beta) if beta == .5 else (candidate if beta else control).detail
    return base + detail


def clipping(raw):
    below = (raw < 0).float().mean()
    above = (raw > 1).float().mean()
    error = raw - raw.clamp(0, 1)
    return torch.stack((below, above, below + above, error.abs().mean(), error.square().mean().sqrt())).tolist()


def path_energy(control, candidate):
    base = candidate.base.double() - control.base.double()
    detail = candidate.detail.double() - control.detail.double()
    base_ms, detail_ms, cross, raw_ms, clipped_ms = torch.stack((
        base.square().mean(), detail.square().mean(), (base * detail).mean(),
        (candidate.raw.double() - control.raw.double()).square().mean(),
        (candidate.fused.double() - control.fused.double()).square().mean(),
    )).tolist()
    base_rms, detail_rms = base_ms ** .5, detail_ms ** .5
    scale = base_rms * detail_rms
    cosine = max(-1., min(1., cross / scale)) if scale else None
    return (base_rms, detail_rms, raw_ms ** .5, clipped_ms ** .5, base_ms, detail_ms, 2 * cross,
            raw_ms, raw_ms - (base_ms + detail_ms + 2 * cross), cosine)


@torch.inference_mode()
def evaluate_pairs(student, teacher, pairs, device, *, smoke):
    results = {arm: [] for arm in ARMS}
    energy = []
    for i, pair in enumerate(pairs, start=1):
        _, sar, ycrcb, (optical_input, sar_input) = source_pair(pair, device)
        shared, encoded, fused_detail = student.prepare(optical_input, sar_input)
        control = teacher(shared, fused_detail, optical_input, sar_input)
        candidate, _, _ = student.decoder(shared, encoded, fused_detail, optical_input, sar_input)
        energy.append(path_energy(control, candidate))
        for arm, (alpha, beta) in ARMS.items():
            raw = compose(control, candidate, alpha, beta)
            image = quantize(raw)
            if arm in (CF1, DCFD) and not torch.equal(raw, (control if arm == CF1 else candidate).raw):
                raise RuntimeError(f"DPCA endpoint mismatch at {pair[0].stem}: {arm}")
            results[arm].append((evaluate(image, ycrcb[:, :, 0], sar, DEFAULT_PROFILE), (), clipping(raw)))
        if smoke:
            native = CFDRE2("CF1")
            native.load_state_dict(torch.load(PARENT, map_location="cpu", weights_only=True)["model"], strict=True)
            native = native.eval().to(device=device, dtype=torch.float32)
            torch.testing.assert_close(control.raw, native(optical_input, sar_input), rtol=0, atol=0)
            torch.testing.assert_close(candidate.fused, student(optical_input, sar_input), rtol=0, atol=0)
            if any(len(rows[0][0]) != 14 for rows in results.values()):
                raise RuntimeError("Expected 14 DPCA metrics per arm")
        if i == 1 or i % 25 == 0 or i == len(pairs):
            print(f"DPCA: {i}/{len(pairs)} scenes", flush=True)
    return results, energy


def confidence_interval(delta):
    if len(delta) < 2:
        return None
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    indices = rng.integers(len(delta), size=(BOOTSTRAP_SAMPLES, len(delta)))
    return np.quantile(delta[indices].mean(axis=1), [.025, .975]).tolist()


def analyze(output, ids, results):
    values = {arm: np.asarray([row[0] for row in rows]) for arm, rows in results.items()}
    common = np.isfinite(np.stack(list(values.values()))).all(axis=0)
    interaction = values[DCFD] - values[BASE] - values[DETAIL] + values[CF1]
    write_csv(output / "interaction_by_scene.csv", ("image", *METRICS), (
        (scene, *(value if valid else None for value, valid in zip(row, np.isfinite(row))))
        for scene, row in zip(ids, interaction)
    ))
    interactions, joint_deterioration = [], []
    for col, name in enumerate(METRICS):
        mask = common[:, col]
        delta = interaction[mask, col]
        interval = confidence_interval(delta)
        interactions.append((name, len(delta), len(delta) / len(ids),
                             float(delta.mean()) if len(delta) else None, *(interval or (None, None))))
        if name in GOALS and interval:
            direction = -1 if name == "Nabf" else 1
            control, base, detail, both = (direction * values[arm][mask, col].mean()
                                           for arm in (CF1, BASE, DETAIL, DCFD))
            adverse = interval[0] > 0 if direction == -1 else interval[1] < 0
            if adverse and min(base, detail) >= control and both < max(base, detail):
                joint_deterioration.append(name)
    write_csv(output / "interaction_summary.csv",
              ("metric", "common_count", "common_fraction", "interaction", "ci_low", "ci_high"), interactions)

    coverage, candidates = {}, {}
    for arm in ARMS:
        coverage[arm], deltas, signed_deltas = {}, {}, []
        for col, name in enumerate(METRICS):
            before, after = values[CF1][:, col], values[arm][:, col]
            baseline, finite = np.isfinite(before), np.isfinite(after)
            lost, gained = baseline & ~finite, ~baseline & finite
            valid = bool(baseline.any() and not lost.any())
            delta = after[baseline] - before[baseline] if valid else np.array([])
            change = float(delta.mean()) if valid else None
            coverage[arm][name] = dict(
                finite_count=int(finite.sum()), finite_fraction=float(finite.mean()),
                baseline_finite_count=int(baseline.sum()), overlap_count=int((baseline & finite).sum()),
                common_count=int(common[:, col].sum()),
                lost_scene_ids=[scene for scene, missing in zip(ids, lost) if missing],
                gained_scene_ids=[scene for scene, added in zip(ids, gained) if added],
                fixed_baseline_delta=change, fixed_baseline_ci95=confidence_interval(delta),
            )
            if name in GOALS:
                signed_deltas.append(-change if name == "Nabf" and valid else change)
                if valid and name in PERCENT:
                    baseline_mean = float(before[baseline].mean())
                    change = 100 * change / baseline_mean if baseline_mean > 0 else None
                deltas[name] = change
        if arm == CF1:
            continue
        result = screen(deltas)
        complete = all(delta is not None for delta in signed_deltas)
        pareto = complete and min(signed_deltas) >= 0 and max(signed_deltas) > 0
        tradeoff = bool(result["improved"] and any(deltas[name] is not None and deltas[name] < floor
                                                   for name, floor in RETENTION.items()))
        category = ("strict_pareto" if pareto else "within_tolerance" if result["passed"] else
                    "structure_information_tradeoff" if tradeoff else "below_screening_threshold")
        candidates[arm] = dict(**result, category=category, strict_pareto=pareto,
                               complete_goal_coverage=complete)

    passed = [arm for arm, result in candidates.items() if result["passed"]]
    base_only = [arm for arm in passed if ARMS[arm][1] == 0]
    detail_only = [arm for arm in passed if ARMS[arm][0] == 0]
    joint = [arm for arm in passed if all(ARMS[arm])]
    if base_only and detail_only:
        decision = "both_single_axes_pass"
    elif base_only:
        decision = "base_axis_passes"
    elif detail_only:
        decision = "detail_axis_passes"
    elif joint:
        decision = "joint_only_passes"
    elif joint_deterioration:
        decision = "inspect_joint_deterioration"
    elif any(item["category"] == "structure_information_tradeoff" for item in candidates.values()):
        decision = "structure_information_tradeoff"
    elif any(item["improved"] for item in candidates.values()):
        decision = "partial_improvement_below_threshold"
    else:
        decision = "no_clear_structure_gain"
    write_json(output / "coverage.json", coverage)
    write_json(output / "screening.json", dict(
        improvement=IMPROVEMENT, retention=RETENTION, percent_metrics=PERCENT, pareto_objectives=GOALS,
        passed_base_axis=base_only, passed_detail_axis=detail_only, passed_joint=joint,
        adverse_corner_interaction_metrics=joint_deterioration, decision=decision, candidates=candidates,
    ))


def register(output, protocol):
    summary_path = output / "registry_metrics.json"
    summaries = read_json(summary_path)
    entries = []
    for arm, (alpha, beta) in ARMS.items():
        metrics = summaries[arm]
        primary = "CF1" if arm == CF1 else "DCFD"
        entry = dict(
            id=f"{GROUP}-{arm}", comparable_group=GROUP, dataset="QXS-SAROPT", split="val", offset=OFFSET,
            sample_count=COUNT, task="fusion", method=f"DPCA α={alpha:g}, β={beta:g}",
            status="development_validation", result_dir=(output / arm).as_posix(),
            metadata_path=(output / "run_metadata.json").as_posix(),
            checkpoint=protocol["checkpoints"][primary], checkpoint_sha256=protocol["checkpoint_hashes"][primary],
            split_manifest=protocol["split_manifest"], split_manifest_sha256=protocol["split_manifest_sha256"],
            metric_profile=DEFAULT_PROFILE, output_policy=protocol["output_policy"], metrics=metrics,
            metric_source=dict(type="json_paths", path=summary_path.as_posix(),
                               paths={name: [arm, name] for name in metrics}),
            notes="DPCA 冻结成图诊断，均值使用九组共同有限场景。",
        )
        if arm not in (CF1, DCFD):
            entry.update(parent_checkpoint=protocol["checkpoints"]["CF1"],
                         parent_checkpoint_sha256=protocol["checkpoint_hashes"]["CF1"])
        entries.append(entry)
    register_many(entries)


def run(device, *, smoke):
    splits, manifest = manifest_pairs(DATA, MANIFEST)
    val_ids = manifest["splits"]["val"]
    if manifest["seed"] != 20260924 or len(val_ids) != 1000:
        raise ValueError("Expected the locked QXS val1000 manifest")
    stop = OFFSET + (1 if smoke else COUNT)
    ids, pairs = val_ids[OFFSET:stop], splits["val"][OFFSET:stop]
    paths = {"CF1": PARENT, "DCFD": checkpoint(4)}
    hashes = {name: sha256_file(path) for name, path in paths.items()}
    config_path = ROOT / "config.json"
    config = read_json(config_path)
    manifest_hash = sha256_file(MANIFEST)
    if (config["parent_checkpoint_sha256"] != hashes["CF1"]
            or config["split_manifest_sha256"] != manifest_hash or config["variant"] != DCFDE2.VARIANT):
        raise ValueError("Expected DCFD-V1 to be trained from this CF1 checkpoint and split")
    sources = (*EVALUATOR_FILES, "e2_dcfd.py", "e2_cfdr.py", "e2_base_anchor.py", "direct_fusion.py",
               "net.py", "lwpd.py", "utils/dataset_os.py", "run_e2_aspr_pilot.py", "run_dcfd_frozen.py",
               Path(__file__).name)
    protocol = dict(
        split="val", offset=OFFSET, scene_ids=ids, device=device_identity(device), inference_precision="fp32",
        checkpoints={name: path.as_posix() for name, path in paths.items()}, checkpoint_hashes=hashes,
        training_config=config_path.as_posix(), training_config_sha256=sha256_file(config_path),
        split_manifest=MANIFEST.as_posix(), split_manifest_sha256=manifest_hash,
        source_sha256={name: sha256_file(Path(name)) for name in sources}, arms={k: list(v) for k, v in ARMS.items()},
        metric_profile=DEFAULT_PROFILE, output_policy="clamp_then_uint8", metrics_only=True,
        bootstrap=dict(seed=BOOTSTRAP_SEED, samples=BOOTSTRAP_SAMPLES, confidence=.95),
    )
    if smoke:
        evaluate_pairs(*load_models(protocol, device), pairs, device, smoke=True)
        print(f"DPCA smoke passed: scene {ids[0]}, both native endpoints, 9 arms × 14 metrics.", flush=True)
        return
    if OUTPUT.exists():
        if read_json(OUTPUT / "run_metadata.json") != protocol:
            raise FileExistsError(f"Preserve previous DPCA results with different provenance: {OUTPUT}")
    else:
        work = OUTPUT.with_name(f".{OUTPUT.name}-pending-{uuid4().hex}")
        work.mkdir(parents=True)
        for arm in ARMS:
            (work / arm).mkdir()
        rows, energy = evaluate_pairs(*load_models(protocol, device), pairs, device, smoke=False)
        summaries = summarize(work, ids, rows, CONTRASTS, diagnostic_fields=CLIPPING, source_metrics=())
        write_csv(work / "path_energy.csv", ("image", *ENERGY), ((scene, *row) for scene, row in zip(ids, energy)))
        analyze(work, ids, rows)
        write_json(work / "registry_metrics.json", summaries)
        write_json(work / "run_metadata.json", protocol)
        work.rename(OUTPUT)
    register(OUTPUT, protocol)
    print(f"DPCA screening: {OUTPUT / 'screening.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke", "val200"))
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    args = parser.parse_args()
    os.chdir(Path(__file__).resolve().parent)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for DPCA validation")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    run(torch.device(args.device), smoke=args.stage == "smoke")


if __name__ == "__main__":
    main()
