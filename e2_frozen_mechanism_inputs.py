"""Shared locked inputs and geometric validity for frozen E2 diagnostics."""

from pathlib import Path, WindowsPath

import cv2
import numpy as np
import torch

from e2_base_anchor import OpticalBaseAnchoredE2
from e2_mcrl_v2_evaluation import data
from run_dcfd_frozen import quantize, source_pair
from run_e2_aspr_pilot import write_csv
from run_e2_iccr_screen import score
from run_qxs_reference_test1000 import DATA, MANIFEST, read_image, read_json, write_json
from train_direct_fusion import sha256_file
from utils.dataset_os import manifest_pairs, validate_manifest_splits
from utils.fusion_metrics import DEFAULT_PROFILE

ROOT = Path("test_result/e2_frozen_mechanisms_v1")
HISTORY = Path("test_result/e2_information_path_v1/fixed4_20261113/diagnosis.json")
VAL32 = Path("test_result/e2_v2h_supervision_v1/val32_20261203/split_manifest.json")
VAL800 = Path("test_result/e2_dcr_v32_full_state_v2/epoch_009/val800_holdout/split_manifest.json")
POLICY = "clamp_then_uint8"
EPS = 1e-10


def lock(cohort):
    history = read_json(HISTORY)
    stored = Path(history["checkpoint"]).resolve()
    if (
        sha256_file(stored) != history["checkpoint_sha256"]
        or sha256_file(MANIFEST) != history["manifest_sha256"]
    ):
        raise ValueError("Frozen Optical Base E2 or the original QXS split changed")
    ids200, pairs200, val200 = data("val200")
    holdout = read_json(VAL800)
    validate_manifest_splits(holdout)
    parent_ids = read_json(MANIFEST)["splits"]["val"]
    development_set = set(ids200)
    complement = [scene for scene in parent_ids if scene not in development_set]
    if (
        holdout["parent_manifest_sha256"] != sha256_file(MANIFEST)
        or holdout["excluded_manifest_sha256"] != sha256_file(val200)
        or len(complement) != 800
        or holdout["splits"]["val"] != complement
    ):
        raise ValueError("Frozen val800 no longer complements val200")
    if cohort == "val32":
        subset = read_json(VAL32)
        validate_manifest_splits(subset)
        ids = subset["splits"]["val"]
        if (
            len(ids) != 32
            or subset["parent_manifest_sha256"] != sha256_file(val200)
            or not set(ids).issubset(ids200)
        ):
            raise ValueError("Unexpected frozen val32")
        lookup = dict(zip(ids200, pairs200))
        pairs, split_file = [lookup[scene] for scene in ids], VAL32
    elif cohort == "fixed4":
        ids = history["scene_ids"]
        lookup = {pair[0].stem: pair for pair in manifest_pairs(DATA, MANIFEST)[0]["val"]}
        pairs, split_file = [lookup[scene] for scene in ids], MANIFEST
    else:
        ids, pairs, split_file = ids200, pairs200, val200
    return (
        ids,
        pairs,
        dict(
            checkpoint=Path(history["checkpoint"]).as_posix(),
            checkpoint_sha256=history["checkpoint_sha256"],
            split_manifest=split_file.as_posix(),
            split_manifest_sha256=sha256_file(split_file),
            parent_manifest=MANIFEST.as_posix(),
            parent_manifest_sha256=sha256_file(MANIFEST),
            confirmation_manifest=VAL800.as_posix(),
            confirmation_manifest_sha256=sha256_file(VAL800),
            metric_profile=DEFAULT_PROFILE,
            output_policy=POLICY,
            checkpoint_history=HISTORY.as_posix(),
            checkpoint_history_sha256=sha256_file(HISTORY),
            split="val",
            cohort=cohort,
            inference_precision="fp32",
            boundary_dilation=2,
        ),
    )


def model_from(record, device):
    with torch.serialization.safe_globals([WindowsPath]):
        state = torch.load(record["checkpoint"], map_location="cpu", weights_only=True)
    model = OpticalBaseAnchoredE2()
    model.load_state_dict(state["model"], strict=True)
    return model.to(device).eval().requires_grad_(False)


def sar_geometry(sar):
    zeros = (sar == 0).astype(np.uint8)
    _, labels = cv2.connectedComponents(zeros, connectivity=8)
    edge = np.unique(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1])))
    border = np.isin(labels, edge[edge != 0])
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    invalid = cv2.dilate(border.astype(np.uint8), kernel) != 0
    return ~invalid, border, (zeros != 0) & ~border


def inputs(pair, device):
    _, sar8, ycc, (o, s) = source_pair(pair, device)
    valid, _, _ = sar_geometry(sar8)
    mask = torch.from_numpy(valid)[None, None].to(device)
    return o, s, mask, ycc[..., 0], sar8


def audit_masks(work, sample=None):
    splits, _ = manifest_pairs(DATA, MANIFEST)
    rows = []
    for split, pairs in splits.items():
        chosen = pairs if sample is None else (sample if split == "val" else [])
        (work / "valid_masks" / split).mkdir(parents=True)
        for i, (optical, sar_path) in enumerate(chosen, 1):
            sar = read_image(sar_path, cv2.IMREAD_GRAYSCALE)
            valid, border, interior = sar_geometry(sar)
            path = work / "valid_masks" / split / f"{optical.stem}.png"
            if not cv2.imwrite(str(path), valid.astype(np.uint8) * 255):
                raise OSError(path)
            rows.append(
                (
                    split,
                    optical.stem,
                    sar.size,
                    int((sar == 0).sum()),
                    int(border.sum()),
                    int(interior.sum()),
                    int((~valid).sum()),
                    int((~valid & interior).sum()),
                )
            )
            if i % 1000 == 0:
                print(f"Geometry {split} {i}/{len(chosen)}", flush=True)
    fields = (
        "split",
        "scene",
        "pixels",
        "zero",
        "edge_connected_zero",
        "interior_zero",
        "invalid_after_dilation",
        "interior_zero_in_dilation_collar",
    )
    write_csv(work / "sar_zero_geometry.csv", fields, rows)
    totals = []
    for split in splits:
        group = [row for row in rows if row[0] == split]
        totals.append((split, len(group), *(sum(row[j] for row in group) for j in range(2, len(fields)))))
    write_csv(work / "sar_zero_summary.csv", ("split", "scenes", *fields[2:]), totals)


def publish(directory, work, record, source_paths, ids):
    write_json(
        work / "run_metadata.json",
        dict(
            record,
            scene_ids=ids,
            source_sha256={name: sha256_file(Path(name)) for name in source_paths},
            artifact_sha256={
                f.relative_to(work).as_posix(): sha256_file(f) for f in sorted(work.rglob("*")) if f.is_file()
            },
        ),
    )
    work.rename(directory)


def cached_report(directory, record):
    if not directory.exists():
        return False
    meta = read_json(directory / "run_metadata.json")
    if any(meta[key] != value for key, value in record.items()):
        raise ValueError(f"Existing run uses another protocol: {directory}")
    for f, digest in meta["source_sha256"].items():
        if sha256_file(Path(f)) != digest:
            raise ValueError(f"Changed diagnostic code: {f}")
    for f, digest in meta["artifact_sha256"].items():
        if sha256_file(directory / f) != digest:
            raise ValueError(f"Changed diagnostic artifact: {f}")
    print(f"Existing verified result: {directory}", flush=True)
    return True


@torch.inference_mode()
def baseline_rows(model, pairs, device):
    for pair in pairs:
        o, s, _, optical, sar = inputs(pair, device)
        yield score(quantize(model(o, s)), optical, sar)
