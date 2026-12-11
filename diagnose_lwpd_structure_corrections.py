"""Attribute trained A1/A2 Detail corrections to four source-structure regions."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from diagnose_lwpd_e2_information_attribution import SETTINGS, region_masks, structure, valid_support
from run_dcfd_frozen import device_identity, quantize, source_pair
from run_e2_drpr_pilot import register_many_safely
from run_e2_iccr_validation import cuda_device
from run_e2_mcrl_pilot import pending
from run_lwpd_e3a import FORMAT, backbone, make_adapter, predict, source_hashes
from run_lwpd_structure_a3_val1000 import ARMS, checkpoint_path
from run_lwpd_structure_ab_full import verify_training
from run_qxs_reference_test1000 import DATA, MANIFEST, read_json, write_json
from train_OS import sha256_file
from utils.dataset_os import manifest_pairs


REGIONS = ("shared", "optical_only", "sar_only", "uncertain_texture")
DEFAULT_OUTPUT = Path("test_result/lwpd_structure_correction_attribution_v1/val1000_seed42")


def write_rows(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def inputs(arms):
    full, manifest = manifest_pairs(DATA, MANIFEST)
    ids = [optical.stem for optical, _ in full["val"]]
    if len(ids) != 1000 or ids != manifest["splits"]["val"]:
        raise ValueError("Expected locked official val1000")
    checkpoints = {arm: checkpoint_path(arm) for arm in arms}
    if any(not path.is_file() for path in checkpoints.values()):
        missing = [path.as_posix() for path in checkpoints.values() if not path.is_file()]
        raise FileNotFoundError(f"Missing completed checkpoints: {missing}")
    parent = read_json(next(iter(checkpoints.values())).parent / "run_metadata.json")["parent"]
    expected = dict(training_manifest_sha256=sha256_file(MANIFEST), checkpoints={"lwpd": parent})
    settings = [verify_training(path.parent, arm, path, expected, 16, 42)
                for arm, path in checkpoints.items()]
    if any(row != settings[0] for row in settings[1:]):
        raise ValueError("Correction checkpoints were not trained under a matched protocol")
    return full["val"], ids, parent, checkpoints


def region_row(scene, arm, modality, region, mask, native, delta):
    selected = torch.as_tensor(mask, device=delta.device).bool()[None, None]
    pixels = int(selected.sum())
    if not pixels:
        return dict(scene_id=scene, arm=arm, modality=modality, region=region, pixels=0,
                    delta_rms=None, native_rms=None, relative_rms=None, delta_energy_fraction=None,
                    native_projection=None, cosine=None)
    selected = selected.expand_as(delta)
    d, x = delta.float()[selected], native.float()[selected]
    d2, x2 = d.square().mean(), x.square().mean()
    dot = (d*x).mean()
    total = delta.float().square().sum().clamp_min(1e-12)
    return dict(scene_id=scene, arm=arm, modality=modality, region=region, pixels=pixels,
                delta_rms=d2.sqrt().item(), native_rms=x2.sqrt().item(),
                relative_rms=(d2/x2.clamp_min(1e-12)).sqrt().item(),
                delta_energy_fraction=(d.square().sum()/total).item(),
                native_projection=(dot/x2.clamp_min(1e-12)).item(),
                cosine=(dot/(d2*x2).sqrt().clamp_min(1e-12)).item())


def summaries(rows):
    groups = defaultdict(list)
    fields = ("delta_rms", "relative_rms", "delta_energy_fraction", "native_projection", "cosine")
    for row in rows:
        groups[row["arm"], row["modality"], row["region"]].append(row)
    output = []
    for (arm, modality, region), items in sorted(groups.items()):
        result = dict(arm=arm, modality=modality, region=region, scenes=len(items),
                      valid_scenes=sum(item["pixels"] > 0 for item in items),
                      total_pixels=sum(item["pixels"] for item in items))
        for field in fields:
            values = np.asarray([item[field] for item in items if item[field] is not None], dtype=float)
            result[f"{field}_mean"] = float(values.mean()) if values.size else None
            result[f"{field}_median"] = float(np.median(values)) if values.size else None
        output.append(result)
    return output


def preview(folder, scene, arm, modality, delta, masks):
    destination = folder / scene / arm
    destination.mkdir(parents=True, exist_ok=True)
    energy = delta.float().square().mean(1)[0].sqrt().cpu().numpy()
    scale = np.quantile(energy, .99)
    Image.fromarray(np.rint(255*np.clip(energy/max(scale, 1e-12), 0, 1)).astype(np.uint8)).save(
        destination / f"{modality}_delta_rms.png")
    labels = np.zeros((*energy.shape, 3), dtype=np.uint8)
    colors = dict(shared=(255, 255, 255), optical_only=(255, 96, 64),
                  sar_only=(64, 160, 255), uncertain_texture=(160, 96, 192))
    for name in REGIONS:
        labels[masks[name]] = colors[name]
    Image.fromarray(labels).save(destination / f"{modality}_regions.png")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=("bg-a1", "bg-a2"))
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--scene-id", help="Single-scene smoke test")
    parser.add_argument("--preview-scene-ids", nargs="+", default=[])
    args = parser.parse_args()
    pairs, all_ids, parent, checkpoints = inputs(tuple(args.arms))
    by_id = dict(zip(all_ids, pairs))
    ids = [args.scene_id] if args.scene_id else all_ids
    if not set(ids) <= set(by_id) or not set(args.preview_scene_ids) <= set(ids):
        parser.error("Scene IDs must belong to locked val1000")
    device = cuda_device(args.device)
    models = backbone(parent, device)
    adapters = {}
    for arm, path in checkpoints.items():
        state = torch.load(path, map_location="cpu", weights_only=True)
        if (state["format"], state["arm"], state["epoch"], state["epoch_complete"], state["parent"]) != (
            FORMAT, arm, 16, True, parent):
            raise ValueError(f"Unexpected checkpoint contents: {path}")
        adapters[arm] = make_adapter(arm, device).eval()
        adapters[arm].load_state_dict(state["stage_a"], strict=True)
    work = pending(args.output_dir)
    rows = []
    for index, scene in enumerate(ids, 1):
        _, sar_u8, _, (optical, sar) = source_pair(by_id[scene], device)
        valid = valid_support(sar_u8)
        refs = [structure(image, valid) for image in (quantize(optical), quantize(sar))]
        masks = region_masks(refs, valid, SETTINGS["default"])
        for arm, adapter in adapters.items():
            _, changed, old, _ = predict(models, adapter, optical, sar, sar > 0)
            for modality, detail, native in zip(("optical", "sar"), changed[1::2], old):
                delta = detail-native
                rows.extend(region_row(scene, arm, modality, name, masks[name], native, delta)
                            for name in REGIONS)
                if scene in args.preview_scene_ids:
                    preview(work / "visualizations", scene, arm, modality, delta, masks)
        if index == 1 or index % 50 == 0 or index == len(ids):
            print(f"Correction attribution {index}/{len(ids)}: {scene}", flush=True)
    aggregate = summaries(rows)
    write_rows(work / "regional_corrections.csv", rows)
    write_rows(work / "summary.csv", aggregate)
    meta = dict(dataset="QXS-SAROPT", split="val", scene_ids=ids,
                split_manifest=MANIFEST.as_posix(), split_manifest_sha256=sha256_file(MANIFEST),
                regions=list(REGIONS), region_settings=SETTINGS["default"],
                checkpoints={arm: dict(checkpoint=path.as_posix(), checkpoint_sha256=sha256_file(path))
                             for arm, path in checkpoints.items()}, parent=parent,
                device=device_identity(device), source_sha256=source_hashes(), script_sha256=sha256_file(Path(__file__)))
    write_json(work / "run_metadata.json", meta)
    work.rename(args.output_dir)
    group = f"QXS-LWPD-STRUCTURE-CORRECTION-ATTRIBUTION-{args.output_dir.name}"
    register_many_safely([dict(
        id=f"{group}-{arm}", comparable_group=group, method=f"{arm} regional Detail correction",
        task="diagnostic", status="diagnostic_single_scene" if len(ids) == 1 else "diagnostic_fixed_subset",
        dataset="QXS-SAROPT", split="val", offset=0,
        sample_count=len(ids), selected_scene_ids=ids, split_manifest=MANIFEST.as_posix(),
        split_manifest_sha256=sha256_file(MANIFEST), checkpoint=path.as_posix(),
        checkpoint_sha256=sha256_file(path), metadata_path=(args.output_dir / "run_metadata.json").as_posix(),
        result_dir=args.output_dir.as_posix(), raw_metrics=(args.output_dir / "regional_corrections.csv").as_posix(),
        metrics={"regional_rows": sum(row["arm"] == arm for row in rows)})
        for arm, path in checkpoints.items()])
    print(args.output_dir / "summary.csv")


if __name__ == "__main__":
    main()
