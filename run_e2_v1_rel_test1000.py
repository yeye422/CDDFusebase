"""Evaluate MCRL checkpoints on QXS test1000 and refresh the five-method table."""

import argparse
import csv
import hashlib
from pathlib import Path

import cv2
import numpy as np
import torch

import run_e2_mcrl_pilot as v1
import run_qxs_reference_test1000 as qxs
from diagnose_e2_v2h_supervision import begin_run, use_fp32
from direct_fusion import DirectFusionCDDFuse
from e2_drpr_evaluation import get_model
from rjrf_evaluation import paired_stats
from run_dcfd_frozen import device_identity, quantize, source_pair
from run_e2_drpr_pilot import register_many_safely
from run_e2_gradient_tolerance import read_rows
from utils.fusion_metrics import DEFAULT_PROFILE, FusionEvaluator


OUTPUT = Path("test_result/e2_mcrl_v1/test1000_v1_rel_r1_ref_fmi_v1")
CANDIDATES = (("v1_rel_r1", "V1-Rel-R1"), ("e2_e16", "LWPD-E2-E16"))
V2_CANDIDATES = (("v2_h_r4", "V2-H-Continue R4"), CANDIDATES[1])
V2_OUTPUT = Path("test_result/e2_scfr_matched_continue_v1/matched_adamw_restart/epoch_004/test1000_ref_fmi_v1")
V2_TRAIN = Path("models/e2_scfr_matched_continue_v1/matched_adamw_restart/epoch_004/V2-H-Continue")
FIVE = (("b0", "B0"), ("b0_spd", "B0+SPD"), ("b0_detail_spd", "B0+Detail-only-SPD"),
        ("c0", "C0-minimax"), ("c0_spd", "C0-minimax+SPD"))
DIRECT = {"b0": qxs.B0_ARCHIVE, "c0": Path("test_result/reliability_v5/frequency_minimax_seed42")}
SPD = Path("test_result/v21_softmask")
SPD_ARCHIVES = {
    "b0_spd": ("spd_nomask_on_b0_test1000", "spd_nomask_on_b0_test1000_fullviz_v1"),
    "b0_detail_spd": ("spd_detail_only_retrained_on_b0_test1000", "spd_detail_only_retrained_on_b0_test1000_fullviz_v1"),
    "c0_spd": ("spd_nomask_fusion_test1000_c0full", "spd_nomask_on_c0_test1000_fullviz_v1"),
}
E2_ARCHIVE = qxs.LEGACY_FMI_OUTPUT / "lwpd_e2"
METRICS = qxs.METRICS
IMAGE_KINDS = ("gray", "rgb", "preview")
SCORERS = ("utils/fusion_metrics.py", "utils/reference_metrics.py", "utils/Evaluator.py")
POLICY = "clamp_then_uint8"


def checkpoint(path, digest):
    path = Path(path)
    if qxs.sha256_file(path) != digest:
        raise ValueError(f"Checkpoint hash mismatch: {path}")
    return dict(checkpoint=path.as_posix(), checkpoint_sha256=digest)


def archive_images(images, ids):
    for kind in IMAGE_KINDS:
        qxs.verify_images(Path(images[kind]), ids)
    return images


def five_sources(ids, manifest):
    result = {}
    inherited_hash = qxs.sha256_file(qxs.MANIFEST)
    expected = dict(offset=0, selected_scene_ids=ids, split_manifest_sha256=inherited_hash,
                    evaluated_pairs=len(ids), output_range_policy="clamp")
    for key, folder in DIRECT.items():
        meta_path = folder / "run_metadata.json"
        meta = qxs.read_json(meta_path)
        # The older B0 metadata omitted the split field; its exact ordered test IDs are recorded.
        if (meta.get("split", "test" if key == "b0" else None) != "test"
                or any(meta.get(field) != value for field, value in expected.items())):
            raise ValueError(f"Unexpected original test protocol: {meta_path}")
        result[key] = dict(checkpoint(meta["checkpoint"], meta["checkpoint_sha256"]),
                           images=archive_images({kind: (folder / kind).as_posix() for kind in IMAGE_KINDS}, ids),
                           archived_metadata_sha256=qxs.sha256_file(meta_path), archived_metadata=meta_path.as_posix())
    for key, (legacy, full) in SPD_ARCHIVES.items():
        meta_path = SPD / full / "summary.json"
        meta = qxs.read_json(meta_path)
        if ((meta["images"], meta["split"], meta["offset"], meta["output_policy"], meta["saved_visual_methods"],
             meta["split_manifest_metadata"]["splits_sha256"]) !=
                (len(ids), "test", 0, POLICY, ["e2_feature"], manifest["splits_sha256"])):
            raise ValueError(f"Unexpected SPD visualization protocol: {meta_path}")
        original, retained = SPD / legacy / "per_image.csv", SPD / full / "per_image.csv"
        legacy_rows, full_rows = (read_rows(path) for path in (original, retained))
        # Prove the retained full images correspond to the methods in the old five-method table.
        if (len(legacy_rows) != len(ids) or len(full_rows) != len(ids) or any(
                left["image"] != right["image"] or any(left[f"e2_feature_{name}"] != right[f"e2_feature_{name}"]
                                                       for name in METRICS)
                for left, right in zip(legacy_rows, full_rows)) or {row["image"] for row in full_rows} != set(ids)):
            raise ValueError(f"Full SPD archive does not reproduce the historical metric rows: {full}")
        model = checkpoint(meta["spd_checkpoint"], meta["spd_checkpoint_sha256"])
        base = checkpoint(meta["c0_checkpoint"], meta["c0_checkpoint_sha256"])
        folders = {kind: (SPD / full / directory / "e2_feature").as_posix()
                   for kind, directory in zip(IMAGE_KINDS, ("images", "rgb", "preview"))}
        result[key] = dict(model, parent_checkpoint=base["checkpoint"], parent_checkpoint_sha256=base["checkpoint_sha256"],
                           images=archive_images(folders, ids), archived_metadata=meta_path.as_posix(),
                           archived_metadata_sha256=qxs.sha256_file(meta_path),
                           verified_legacy_rows={path.as_posix(): qxs.sha256_file(path) for path in (original, retained)})
    return result


def e2_source(ids, manifest_hash):
    path = E2_ARCHIVE / "reference_metadata.json"
    meta = qxs.read_json(path)
    if ((meta["scene_ids"], meta["split_manifest_sha256"], meta["metric_profile"], meta["source_output_policy"],
         meta["split"], meta["offset"]) != (ids, manifest_hash, DEFAULT_PROFILE, POLICY, "test", 0) or
        (meta["evaluator_sha256"], meta["fmi_evaluator_sha256"]) != tuple(
            qxs.sha256_file(Path(name)) for name in SCORERS[1:])):
        raise ValueError("Historical LWPD-E2 metrics use a different test protocol")
    metrics = E2_ARCHIVE / "metrics.csv"
    qxs.read_test_rows(metrics, ids)
    return dict(checkpoint(meta["checkpoint"], meta["checkpoint_sha256"]),
                images=archive_images(meta["images"], ids), archived_metrics=metrics.as_posix(),
                archived_metrics_sha256=qxs.sha256_file(metrics), archived_metadata=path.as_posix(),
                archived_metadata_sha256=qxs.sha256_file(path))


@torch.inference_mode()
def infer(source, pairs, work, device):
    if source.get("continuation_policy") == "matched_adamw_restart":
        saved = torch.load(source["checkpoint"], map_location="cpu", weights_only=True)
        if (saved["arm"], saved["epoch"], saved["policy"]) != ("V2-H-Continue", 4, "matched_adamw_restart"):
            raise ValueError("Unexpected V2-H continuation checkpoint")
        model = DirectFusionCDDFuse("lwpd_e2")
        model.load_state_dict(saved["model"], strict=True)
        model = model.to(device).eval().requires_grad_(False)
    else:
        model = get_model("V1-Rel-R1", source["checkpoint"], device)
    for kind in IMAGE_KINDS:
        (work / kind).mkdir()
    for optical_path, sar_path in pairs:
        optical, sar, ycc, inputs = source_pair((optical_path, sar_path), device)
        fused = quantize(model(*inputs))
        ycc[:, :, 0] = fused
        rgb = cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)
        preview = np.concatenate((optical, cv2.cvtColor(sar, cv2.COLOR_GRAY2BGR), rgb), axis=1)
        for kind, image in zip(IMAGE_KINDS, (fused, rgb, preview)):
            if not cv2.imwrite(str(work / kind / f"{optical_path.stem}.png"), image):
                raise OSError(f"Could not save {kind} for {optical_path.stem}")


def score_pngs(folder, pairs, label):
    rows = []
    for index, (optical_path, sar_path) in enumerate(pairs, 1):
        scene = optical_path.stem
        optical = qxs.read_image(optical_path, cv2.IMREAD_COLOR)
        optical = cv2.cvtColor(optical, cv2.COLOR_BGR2YCrCb)[:, :, 0]
        sar = qxs.read_image(sar_path, cv2.IMREAD_GRAYSCALE)
        fused = qxs.read_image(folder / f"{scene}.png", cv2.IMREAD_UNCHANGED)
        if fused.dtype != np.uint8 or fused.shape != sar.shape or fused.shape != optical.shape:
            raise ValueError(f"Invalid grayscale fusion image: {folder / (scene + '.png')}")
        rows.append((scene, *FusionEvaluator.metric_vector(fused, optical, sar)))
        if index == 1 or index % 50 == 0 or index == len(pairs):
            print(f"{label} {index}/{len(pairs)}", flush=True)
    return rows


def save_scores(path, rows):
    values = np.asarray([row[1:] for row in rows], dtype=float)
    finite = [col[np.isfinite(col)] for col in values.T]
    mean = [v.mean() if v.size else float("nan") for v in finite]
    std = [v.std() if v.size else float("nan") for v in finite]
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("image", *METRICS))
        writer.writerows((*rows, ("mean", *mean), ("std", *std)))


def method(folder, source, protocol, pairs, device, new=False):
    metadata = dict(protocol, **source)
    if new:
        metadata["images"] = {kind: (folder / kind).as_posix() for kind in IMAGE_KINDS}
    if folder.exists():
        if qxs.read_json(folder / "reference_metadata.json") != metadata:
            raise ValueError(f"Existing results use a different protocol: {folder}")
    else:
        work = begin_run(folder)
        if new:
            infer(source, pairs, work, device)
            archive_images({kind: (work / kind).as_posix() for kind in IMAGE_KINDS}, protocol["scene_ids"])
            gray = work / "gray"
        else:
            gray = Path(source["images"]["gray"])
        if "archived_metrics" in source:
            stored = {row["image"]: row for row in read_rows(Path(source["archived_metrics"]))}
            rows = [(scene, *(float(stored[scene][key]) for key in METRICS)) for scene in protocol["scene_ids"]]
        else:
            rows = score_pngs(gray, pairs, folder.name)
        save_scores(work / "metrics.csv", rows)
        qxs.read_test_rows(work / "metrics.csv", protocol["scene_ids"])
        qxs.write_json(work / "reference_metadata.json", metadata)
        work.rename(folder)
    if new:
        archive_images(metadata["images"], protocol["scene_ids"])
    return qxs.summarize(folder / "metrics.csv", protocol["scene_ids"])


def register(panel, methods, sources, results, protocol):
    tag = hashlib.sha256(panel.as_posix().encode()).hexdigest()[:12].upper()
    prefix = "V2-H-R4" if methods == V2_CANDIDATES else "V1-REL-R1"
    group = f"QXS-{prefix}-TEST1000-REF-FMI-{tag}"
    entries = []
    for key, label in methods:
        folder = panel / key
        info = sources[key]
        metrics = {name: record["mean"] for name, record in results[key].items() if record["mean"] is not None}
        path = (folder / "metrics.csv").as_posix()
        provenance = {key: value for key, value in info.items() if key in (
            "checkpoint", "checkpoint_sha256", "parent_checkpoint", "parent_checkpoint_sha256")}
        entries.append(dict(id=f"{group}-{key}", comparable_group=group, method=label, dataset="QXS-SAROPT",
            task="fusion", status="reference_candidate_test", split="test", offset=0, sample_count=1000,
            selected_scene_ids=protocol["scene_ids"], result_dir=folder.as_posix(), raw_metrics=path,
            metadata_path=(folder / "reference_metadata.json").as_posix(), split_manifest=protocol["split_manifest"],
            split_manifest_sha256=protocol["split_manifest_sha256"], metric_profile=DEFAULT_PROFILE, output_policy=POLICY,
            metrics=metrics, metric_source=dict(type="csv_mean", path=path), **provenance))
    register_many_safely(entries)


def report(panel, methods, sources, pairs, protocol, device, smoke, candidate=None):
    results = {key: method(panel / key, sources[key], protocol, pairs, device, new=key == candidate)
               for key, _ in methods}
    qxs.write_comparison(panel, results, protocol, methods=methods)
    if candidate is not None:
        rows = {key: qxs.read_test_rows(panel / key / "metrics.csv", protocol["scene_ids"])[:-2] for key, _ in methods}
        paired = {}
        for metric in METRICS:
            values = {key: np.asarray([float(row[metric]) for row in subset]) for key, subset in rows.items()}
            valid = np.isfinite(values["e2_e16"]) & np.isfinite(values[candidate])
            paired[metric] = paired_stats(values, valid, "e2_e16", candidate)
        qxs.write_json(panel / "paired_vs_e2.json", paired)
    if not smoke:
        register(panel, methods, sources, results, protocol)


def candidate_source(name, verified_e2):
    if name == "v2-h-r4":
        path = V2_TRAIN / "run_metadata.json"
        record = qxs.read_json(path)
        if (record["arm"], record["epoch"], record["continuation_policy"], record["cumulative_updates"],
            Path(record["checkpoint"])) != ("V2-H-Continue", 4, "matched_adamw_restart", 4000, V2_TRAIN / "epoch_004.pth"):
            raise ValueError("Unexpected V2-H fourth-round training record")
        return dict(checkpoint(record["checkpoint"], record["checkpoint_sha256"]),
                    training_metadata=path.as_posix(), training_metadata_sha256=qxs.sha256_file(path),
                    continuation_policy=record["continuation_policy"], training_round=record["epoch"],
                    parent_checkpoint=record["previous_checkpoint"], parent_checkpoint_sha256=record["previous_checkpoint_sha256"])

    run = v1.read_epoch("E2-Rel", 1)
    if run["protocol"]["resume_checkpoint"]["checkpoint_sha256"] != verified_e2["checkpoint_sha256"]:
        raise ValueError("V1-Rel-R1 was not initialized from the archived E2-E16 reference")
    path = Path(run["checkpoint"]).parent / "run_metadata.json"
    return dict(checkpoint(run["checkpoint"], run["checkpoint_sha256"]),
                training_metadata=path.as_posix(), training_metadata_sha256=qxs.sha256_file(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--candidate", choices=("v1-rel-r1", "v2-h-r4"), default="v1-rel-r1")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--smoke", action="store_true", help="One test scene per method, without registration")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("CUDA is required")
    if args.smoke and (args.output_dir is None or args.output_dir in (OUTPUT, V2_OUTPUT)):
        parser.error("Smoke requires a separate --output-dir")
    methods = V2_CANDIDATES if args.candidate == "v2-h-r4" else CANDIDATES
    output = args.output_dir or (V2_OUTPUT if args.candidate == "v2-h-r4" else OUTPUT)
    use_fp32()
    device = torch.device(args.device)
    splits, manifest = qxs.manifest_pairs(qxs.DATA, qxs.MANIFEST)
    ids = [optical.stem for optical, _ in splits["test"]]
    if len(ids) != 1000 or ids != manifest["splits"]["test"]:
        raise ValueError("Expected the fixed ordered QXS test1000 split")
    manifest_hash = qxs.sha256_file(qxs.MANIFEST)
    verified_e2 = e2_source(ids, manifest_hash)
    active = candidate_source(args.candidate, verified_e2)
    pairs = splits["test"][:1] if args.smoke else splits["test"]
    protocol = dict(scene_ids=[p[0].stem for p in pairs], split_manifest=qxs.MANIFEST.as_posix(),
                    split_manifest_sha256=manifest_hash, split="test", offset=0, metric_profile=DEFAULT_PROFILE,
                    output_policy=POLICY, inference_precision="fp32", device=device_identity(device),
                    fmi_description="PaperEvaluator 全图 DCT 互信息之和", smoke=args.smoke,
                    source_sha256={name: qxs.sha256_file(Path(name)) for name in (Path(__file__).name, *SCORERS,
                        "direct_fusion.py", "net.py", "lwpd.py", "run_dcfd_frozen.py", "run_qxs_reference_test1000.py")})
    key = methods[0][0]
    panel = "v2_h_r4_vs_e2" if key == "v2_h_r4" else "v1_vs_e2"
    report(output / panel, methods, {key: active, "e2_e16": verified_e2}, pairs, protocol, device, args.smoke, candidate=key)
    five_panel = (output if args.smoke else OUTPUT) / "five_method_comparison"
    report(five_panel, FIVE, five_sources(ids, manifest), pairs,
           protocol, device, args.smoke)


if __name__ == "__main__":
    main()
