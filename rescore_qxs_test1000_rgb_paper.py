"""Rescore the eight QXS comparison methods from their saved RGB PNGs."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from run_e2_aspr_pilot import summarize
from run_qxs_reference_test1000 import DATA, MANIFEST, read_image, write_json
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
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--smoke", action="store_true", help="Score one scene without writing results")
    args = parser.parse_args()
    manifest_path = (ROOT / MANIFEST).resolve()
    splits, manifest = manifest_pairs((ROOT / DATA).resolve(), manifest_path)
    validate_manifest_splits(manifest)
    pairs = splits["test"]
    ids = [optical.stem for optical, _ in pairs]
    if len(ids) != 1000 or ids != manifest["splits"]["test"]:
        raise ValueError("Expected the fixed QXS test1000 scene list")
    for name, folder in ARCHIVES.items():
        missing = set(ids) - {path.stem for path in folder.glob("*.png")}
        if missing:
            raise ValueError(f"{name}: {len(missing)} missing RGB PNGs in {folder}")
    if args.smoke:
        score(pairs[:1], ARCHIVES)
        return

    output = args.output_dir.resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".rgb-paper-", dir=output.parent) as stage:
        work = Path(stage) / "result"
        work.mkdir()
        for name in ARCHIVES:
            (work / name).mkdir()
        rows = score(pairs, ARCHIVES)
        means = summarize(work, ids, rows, [], diagnostic_fields=(), source_metrics=())
        write_json(work / "summary.json", means)
        write_json(work / "run_metadata.json", {
            "split": "test", "scene_ids": ids, "split_manifest": manifest_path.as_posix(),
            "split_manifest_sha256": sha256_file(manifest_path), "metric_profile": "paper",
            "output_policy": "saved_rgb_uint8_then_y", "conversion": "cv2.COLOR_BGR2YCrCb[:, :, 0]",
            "rgb_archives": {name: folder.as_posix() for name, folder in ARCHIVES.items()},
        })
        work.rename(output)
    print(output)


if __name__ == "__main__":
    main()
