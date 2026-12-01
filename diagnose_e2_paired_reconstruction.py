"""Verify the frozen E2 reconstruction audit and monitor trained DRPR readouts."""

import csv
import json
from pathlib import Path

import numpy as np
import torch

from audit_e2_foundation import OUTPUT, PROTOCOL, compare
from run_dcfd_frozen import quantize, source_pair
from run_e2_aspr_pilot import write_csv
from run_e2_gradient_weight_pilot import CHECKPOINT
from run_qxs_reference_test1000 import read_json
from train_direct_fusion import sha256_file
from utils.fusion_metrics import DEFAULT_PROFILE


METRICS = ("ssim", "psnr", "highpass_corr")
P0_FLOORS = {"ssim": -.01, "highpass_corr": -.03}


def cohorts():
    return read_json(PROTOCOL)["audit_cohorts"]


def verified_p0():
    archive = OUTPUT / "per_image.csv"
    metadata = OUTPUT / "run_metadata.json"
    meta = read_json(metadata)
    groups = cohorts()
    if (meta["scene_ids"] != sum(groups.values(), []) or meta["metric_profile"] != DEFAULT_PROFILE
            or meta["split_manifest_sha256"] != sha256_file(PROTOCOL)
            or meta["checkpoints"][CHECKPOINT.as_posix()] != sha256_file(CHECKPOINT)):
        raise ValueError("P0 reconstruction archive does not match the frozen baseline and scenes")
    with archive.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    lookup = {(row["cohort"], row["scene_id"], row["image"], row["reference"]): row for row in rows}
    if len(lookup) != len(rows):
        raise ValueError("Duplicate P0 scene/readout rows")
    summary = {}
    for group, ids in groups.items():
        summary[group] = {}
        for arm, source in (("e2_recon_O", "O"), ("e2_recon_O_constant_S", "O"),
                            ("e2_recon_S", "S"), ("e2_fused", "O")):
            summary[group][arm] = {
                metric: float(np.mean([float(lookup[group, scene, arm, source][metric]) for scene in ids]))
                for metric in METRICS
            }
        changes = {}
        for metric, floor in P0_FLOORS.items():
            deltas = {scene: float(lookup[group, scene, "e2_recon_O", "O"][metric])
                      - float(lookup[group, scene, "e2_recon_O_constant_S", "O"][metric]) for scene in ids}
            values = np.asarray(list(deltas.values()))
            if not np.isfinite(values).all():
                raise FloatingPointError(f"Non-finite P0 metric: {group}/{metric}")
            changes[metric] = dict(mean=float(values.mean()), min=float(values.min()), max=float(values.max()),
                                   scenes_below_reference={s: d for s, d in deltas.items() if d < floor})
        summary[group]["paired_changes_real_minus_zero"] = changes
    passed = all(group["paired_changes_real_minus_zero"][key]["mean"] >= floor
                 for group in summary.values() for key, floor in P0_FLOORS.items())
    return dict(passed=passed, reference_floors=P0_FLOORS, cohorts=summary,
                source_csv=archive.as_posix(), source_csv_sha256=sha256_file(archive),
                source_metadata_sha256=sha256_file(metadata))


@torch.inference_mode()
def monitor(model, pairs_by_id, device, output):
    model.eval()
    rows = []
    for group, ids in cohorts().items():
        for scene in ids:
            _, sar, ycc, (o, s) = source_pair(pairs_by_id[scene], device)
            bo, do, bs, ds = model.encode_pair(o, s)
            for channel, tensor, base, detail, source in (
                    ("O", o, bo, do, ycc[:, :, 0]), ("S", s, bs, ds, sar)):
                values = compare(quantize(model.reconstruct(tensor, base, detail)), source)
                rows.append((group, scene, channel, *(values[key] for key in METRICS)))
    write_csv(output, ("cohort", "scene_id", "source", *METRICS), rows)


if __name__ == "__main__":
    import os

    os.chdir(Path(__file__).resolve().parent)
    print(json.dumps(verified_p0(), indent=2, allow_nan=False))
