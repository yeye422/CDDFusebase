"""Attribute saved CSAFD vs CDDFuse test1000 differences to SAR-mask regions."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from train_csafd_a2 import DATA, ROOT, read_pair
from utils.dataset_os import manifest_pairs
from utils.Evaluator import PaperEvaluator as Paper


RESULTS = ROOT / "test_result"
CSAFD = RESULTS / "csafd_v1_full_scratch_matched16/seed42_epoch16_test1000"
HISTORY = RESULTS / "qxs_cddfuse_lwpd_matched_rgb_paper_test1000_v1"


def load_rgb_y(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)[:, :, 0]


def nabf_contributions(image, sources):
    (go, ao), (gs, ass) = sources
    gf, af = Paper.Qabf_getArray(image.astype(np.float64))
    qo = Paper.Qabf_getQabf(ao, go, af, gf)
    qs = Paper.Qabf_getQabf(ass, gs, af, gf)
    denominator = (go + gs).sum()
    if denominator <= Paper._EPS:
        return np.zeros_like(go)
    return (gf > np.maximum(go, gs)) * ((1 - qo) * go + (1 - qs) * gs) / denominator


def region_masks(sar, radius):
    valid = (sar > 0).astype(np.uint8)
    kernel = np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)
    near_invalid = cv2.dilate(1 - valid, kernel).astype(bool)
    near_valid = cv2.dilate(valid, kernel).astype(bool)
    valid = valid.astype(bool)
    return {
        "invalid_edge": ~valid & near_valid,
        "valid_edge": valid & near_invalid,
        "invalid_interior": ~valid & ~near_valid,
        "valid_interior": valid & ~near_invalid,
    }


def compare_scene(pair, control_rgb, csafd_rgb, radius):
    *_, optical, sar, _ = read_pair(pair, "cpu")
    stem = pair[0].stem
    old = load_rgb_y(control_rgb / f"{stem}.png")
    new = load_rgb_y(csafd_rgb / f"{stem}.png")
    if old.shape != optical.shape or new.shape != optical.shape:
        raise ValueError(f"Mismatched image sizes for {stem}")
    sources = tuple(Paper.Qabf_getArray(source.astype(np.float64)) for source in (optical, sar))
    artifact_delta = nabf_contributions(new, sources) - nabf_contributions(old, sources)
    masks = region_masks(sar, radius)
    edge = masks["invalid_edge"] | masks["valid_edge"]
    # These two metrics use value distributions/correlations, so their regional
    # sensitivity is measured by replacing pixels and scoring the whole image.
    hybrid_edge = np.where(edge, old, new)
    hybrid_invalid = np.where(sar == 0, old, new)
    frame = np.ones_like(edge)
    frame[1:-1, 1:-1] = False
    row = {
        "nabf_delta": float(artifact_delta.sum()),
        "image_frame_nabf_delta": float(artifact_delta[frame].sum()),
        "MI_optical_delta": Paper._mutual_information_bits(optical, new)
        - Paper._mutual_information_bits(optical, old),
        "MI_sar_delta": Paper._mutual_information_bits(sar, new)
        - Paper._mutual_information_bits(sar, old),
        "SCD_optical_delta": Paper._correlation(optical, new.astype(float) - sar)
        - Paper._correlation(optical, old.astype(float) - sar),
        "SCD_sar_delta": Paper._correlation(sar, new.astype(float) - optical)
        - Paper._correlation(sar, old.astype(float) - optical),
    }
    for name, mask in masks.items():
        row[f"{name}_area"] = float(mask.mean())
        row[f"{name}_nabf_delta"] = float(artifact_delta[mask].sum())
    for name in ("MI", "SCD"):
        metric = getattr(Paper, name)
        original, current = (metric(image, optical, sar) for image in (old, new))
        row[f"{name}_delta"] = current - original
        row[f"{name}_recovered_by_edge"] = metric(hybrid_edge, optical, sar) - current
        row[f"{name}_recovered_by_invalid"] = metric(hybrid_invalid, optical, sar) - current
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument("--scene", help="Single test scene ID")
    scope.add_argument("--all", action="store_true", help="Analyze all 1000 saved test scenes")
    parser.add_argument("--radius", type=int, default=1)
    args = parser.parse_args()
    if args.radius < 1:
        parser.error("--radius must be positive")

    history = json.loads((HISTORY / "run_metadata.json").read_text(encoding="utf-8"))
    current = json.loads((CSAFD / "run_metadata.json").read_text(encoding="utf-8"))
    for key in ("split", "split_manifest_sha256", "metric_profile"):
        if history[key] != current[key]:
            raise ValueError(f"Incompatible evaluation metadata: {key}")
    splits, _ = manifest_pairs(DATA, current["split_manifest"])
    pairs = {pair[0].stem: pair for pair in splits["test"]}
    if len(pairs) != 1000 or set(pairs) != set(history["scene_ids"]):
        raise ValueError("Historical and current test IDs differ")
    if args.scene and args.scene not in pairs:
        parser.error(f"Unknown test scene: {args.scene}")
    selected = [pairs[args.scene]] if args.scene else list(pairs.values())
    rows = []
    for index, pair in enumerate(selected, 1):
        rows.append(compare_scene(pair, Path(history["rgb_archives"]["control"]), CSAFD / "rgb", args.radius))
        if index % 100 == 0:
            print(f"{index}/{len(selected)}", flush=True)
    groups = {
        "with_invalid_sar": [r for r in rows if r["invalid_edge_area"] + r["invalid_interior_area"] > 0],
        "all_sar_valid": [r for r in rows if r["invalid_edge_area"] + r["invalid_interior_area"] == 0],
    }
    print(json.dumps({
        "scene_count": len(rows), "scene": args.scene, "radius": args.radius,
        "groups": {
            name: {
                "n": len(group),
                **({key: float(np.mean([r[key] for r in group])) for key in ("MI_delta", "SCD_delta", "nabf_delta")}
                   if group else {}),
            }
            for name, group in groups.items()
        },
        "mean_per_scene": {key: float(np.mean([r[key] for r in rows])) for key in rows[0]},
    }, indent=2))


if __name__ == "__main__":
    main()
