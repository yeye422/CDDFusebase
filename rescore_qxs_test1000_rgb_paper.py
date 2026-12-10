"""Rescore QXS comparison methods from their saved RGB PNGs."""

import argparse
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

from run_e2_aspr_pilot import summarize, write_csv
from run_e2_drpr_pilot import register_many_safely
from run_qxs_reference_test1000 import DATA, MANIFEST, read_image, read_json, write_json
from train_direct_fusion import sha256_file
from utils.dataset_os import manifest_pairs, validate_manifest_splits
from utils.Evaluator import PaperEvaluator


ROOT = Path(__file__).resolve().parent
EXTERNAL = ROOT.parent / "comparation/results"
ARCHIVES = {
    **{name: EXTERNAL / "qxslab_paper_1000_manual" / name / "rgb"
       for name in ("wavelet", "u2fusion", "laplacian")},
    **{name: EXTERNAL / "qxs_torch_cuda_test1000" / name / "rgb"
       for name in ("emma", "swinfusion", "mlfuse", "tita")},
    "lwpd_e2": ROOT / "test_result/lwpd_qxs_full_v1/e2_seed42_test1000/rgb",
}
OUTPUT = ROOT / "test_result/qxs_test1000_rgb_paper_v1"
MATCHED_OUTPUT = ROOT / "test_result/qxs_cddfuse_lwpd_matched_rgb_paper_test1000_v1"
MATCHED_ARCHIVES = {
    "control": ROOT / "test_result/cddfuse_control_train8000_fullimage_amp_v1/test1000_rgb_archive_v1/control/rgb",
    "lwpd": ROOT / "test_result/cddfuse_lwpd_replacement_train8000_fullimage_amp_v1/test1000/lwpd/rgb",
}
MATCHED_MODELS = {
    "control": "cddfuse_control_train8000_fullimage_amp_v1",
    "lwpd": "cddfuse_lwpd_replacement_train8000_fullimage_amp_v1",
}
MATCHED_LABELS = {"control": "原版 CDDFuse，train8000", "lwpd": "CDDFuse 仅替换 LWPD 分解，train8000"}
OPTICAL_BASE_OUTPUT = ROOT / "test_result/qxs_optical_base_lwpd_e2_rgb_paper_test1000_v1"
OPTICAL_BASE_ARCHIVES = {
    "optical_base": ROOT / "test_result/qxs_reference_v2_candidate_test1000_v1/lwpd_e2_scratch/rgb",
}
OPTICAL_BASE_MODELS = {"optical_base": "e2_scratch_base_anchor_v1"}
OPTICAL_BASE_LABELS = {"optical_base": "LWPD-E2 光学 Base 锚定版，train8000"}
POLICY = "saved_rgb_uint8_then_y"


def verify_checkpoints(archives, models, ids, manifest_hash):
    checkpoints = {}
    for name, folder in archives.items():
        archive_root = folder.parent.parent if name == "lwpd" else folder.parent
        meta = read_json(archive_root / "run_metadata.json")
        checkpoint = Path("models") / models[name] / "seed42/epoch_016.pth"
        digest = sha256_file(ROOT / checkpoint)
        saved_ids = meta.get("selected_scene_ids", meta.get("scene_ids"))
        if (saved_ids, meta.get("split_manifest_sha256"), meta.get("checkpoint_sha256")) != (
            ids, manifest_hash, digest
        ):
            raise ValueError(f"RGB archive metadata differs from the locked split or checkpoint: {archive_root}")
        checkpoints[name] = {"checkpoint": checkpoint.as_posix(), "checkpoint_sha256": digest}
    return checkpoints


def write_matched_table(work, means, ids):
    excluded = read_json(work / "excluded_scene_ids.json")
    rows = []
    for metric in PaperEvaluator.METRIC_NAMES:
        count = len(ids) - len(excluded[metric])
        control = means["control"].get(metric)
        lwpd = means["lwpd"].get(metric)
        delta = lwpd - control if count else None
        rows.append((metric, count, control, lwpd, delta))
    write_csv(work / "comparison.csv", ("metric", "common_count", "control", "lwpd", "lwpd_minus_control"), rows)


def register_results(output, ids, manifest_hash, checkpoints, means, group, labels):
    relative = output.relative_to(ROOT)
    summary = (relative / "summary.json").as_posix()
    register_many_safely([
        dict(
            id=f"{group}-{name}", comparable_group=group, method=labels[name],
            task="fusion", status="archived_test_comparison", dataset="QXS-SAROPT", split="test", offset=0,
            sample_count=len(ids), selected_scene_ids=ids, split_manifest=MANIFEST.as_posix(),
            split_manifest_sha256=manifest_hash, **checkpoints[name], metric_profile="paper", output_policy=POLICY,
            metadata_path=(relative / "run_metadata.json").as_posix(), result_dir=(relative / name).as_posix(),
            raw_metrics=(relative / name / "metrics.csv").as_posix(), metrics=means[name],
            metric_source=dict(type="json_paths", path=summary, paths={metric: [name, metric] for metric in means[name]}),
        ) for name in checkpoints
    ])


def rgb_y(path):
    bgr = read_image(path, cv2.IMREAD_UNCHANGED)
    if bgr.dtype != np.uint8 or bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError(f"Expected an 8-bit three-channel image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)[:, :, 0]


def score(pairs, archives):
    rows = {name: [] for name in archives}
    for index, (optical_path, sar_path) in enumerate(pairs, 1):
        scene = optical_path.stem
        optical_y = rgb_y(optical_path)
        sar = read_image(sar_path, cv2.IMREAD_GRAYSCALE)
        for name, folder in archives.items():
            fused_y = rgb_y(folder / f"{scene}.png")
            rows[name].append((PaperEvaluator.metric_vector(fused_y, optical_y, sar), (), ()))
        if index == 1 or index % 25 == 0 or index == len(pairs):
            print(f"RGB-to-Y paper: {index}/{len(pairs)}", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--matched", action="store_true", help="Compare the two matched train8000 checkpoints")
    mode.add_argument("--optical-base", action="store_true", help="Rescore the archived optical Base LWPD-E2")
    parser.add_argument("--smoke", action="store_true", help="Score one scene without writing results")
    args = parser.parse_args()
    manifest_path = (ROOT / MANIFEST).resolve()
    splits, manifest = manifest_pairs((ROOT / DATA).resolve(), manifest_path)
    validate_manifest_splits(manifest)
    pairs = splits["test"]
    ids = [optical.stem for optical, _ in pairs]
    if len(ids) != 1000 or ids != manifest["splits"]["test"]:
        raise ValueError("Expected the fixed QXS test1000 scene list")
    archives, models, default_output = ARCHIVES, {}, OUTPUT
    if args.matched:
        archives, models, default_output = MATCHED_ARCHIVES, MATCHED_MODELS, MATCHED_OUTPUT
    elif args.optical_base:
        archives, models, default_output = OPTICAL_BASE_ARCHIVES, OPTICAL_BASE_MODELS, OPTICAL_BASE_OUTPUT
    for name, folder in archives.items():
        missing = set(ids) - {path.stem for path in folder.glob("*.png")}
        if missing:
            raise ValueError(f"{name}: {len(missing)} missing RGB PNGs in {folder}")
    manifest_hash = sha256_file(manifest_path)
    checkpoints = verify_checkpoints(archives, models, ids, manifest_hash) if models else {}
    if args.smoke:
        score(pairs[:1], archives)
        return

    output = (args.output_dir or default_output).resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    work = output.with_name(f".{output.name}.pending-{uuid4().hex}")
    work.mkdir(parents=True)
    for name in archives:
        (work / name).mkdir()
    rows = score(pairs, archives)
    means = summarize(work, ids, rows, [], diagnostic_fields=(), source_metrics=())
    write_json(work / "summary.json", means)
    write_json(work / "run_metadata.json", {
        "split": "test", "scene_ids": ids, "split_manifest": manifest_path.as_posix(),
        "split_manifest_sha256": manifest_hash, "metric_profile": "paper",
        "output_policy": POLICY, "conversion": "cv2.COLOR_BGR2YCrCb[:, :, 0]",
        "rgb_archives": {name: folder.as_posix() for name, folder in archives.items()},
        "checkpoints": checkpoints,
    })
    if args.matched:
        write_matched_table(work, means, ids)
    work.rename(output)
    if args.matched and output == MATCHED_OUTPUT:
        register_results(output, ids, manifest_hash, checkpoints, means,
                         "QXS-CDDFUSE-LWPD-MATCHED-RGB-PAPER-TEST1000-V1", MATCHED_LABELS)
    elif args.optical_base and output == OPTICAL_BASE_OUTPUT:
        register_results(output, ids, manifest_hash, checkpoints, means,
                         "QXS-OPTICAL-BASE-LWPD-E2-RGB-PAPER-TEST1000-V1", OPTICAL_BASE_LABELS)
    print(output)


if __name__ == "__main__":
    main()
