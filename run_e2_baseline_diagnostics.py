"""Diagnose the original completed LWPD-E2 on archived test and locked val scenes."""

import argparse
import os
from pathlib import Path, WindowsPath
from types import SimpleNamespace
from uuid import uuid4

import cv2
import numpy as np
import torch

import run_ssca as cf1
import train_lwpd as trainer
from direct_fusion import DirectFusionCDDFuse
from run_cf1_ft_attribution import PARAMETERS, PROBE_SCALES, stats
from run_dcfd_frozen import device_identity, require_unchanged, snapshot
from run_dpca_sourcewise import AGGREGATION, SOURCE_FIELDS, sourcewise_pairs
from run_e2_aspr_pilot import write_csv
from run_e2_matched_no_pac import register_many
from run_qxs_reference_test1000 import (
    BASELINES, DATA, LWPD, MANIFEST, read_image, read_json, verify_images, write_json,
)
from train_direct_fusion import sha256_file
from utils.dataset_os import manifest_pairs
from utils.fusion_metrics import DEFAULT_PROFILE, FusionEvaluator


ROOT = Path("test_result/lwpd_e2_baseline_diagnostics_v1")
E2 = "LWPD-E2-E16"
CHECKPOINT = Path("models/lwpd_qxs_ablation_v1/e2_seed42/epoch_016.pth")
E2_ARCHIVE = LWPD / "e2_seed42_test1000"
EXTERNAL = BASELINES.parent / "qxs_torch_cuda_test1000"
CF1_ARCHIVE = cf1.OUTPUTS["gradient"]
SOURCE_METRICS = (*AGGREGATION, "PSNR")
FIELDS = (*SOURCE_FIELDS, "PSNR_O", "PSNR_S", *(f"{metric}_O_minus_S" for metric in SOURCE_METRICS))


def verified_checkpoint(path, expected_hash):
    digest = sha256_file(path)
    if expected_hash is not None and digest != expected_hash:
        raise ValueError(f"Archive checkpoint hash mismatch: {path}")
    return dict(checkpoint=path.as_posix(), checkpoint_sha256=digest)


def test_archives(ids, manifest, manifest_hash):
    e2_meta_path = E2_ARCHIVE / "run_metadata.json"
    e2 = read_json(e2_meta_path)
    if (e2["variant"], e2["split"], e2["offset"], e2["output_range_policy"],
            e2["selected_scene_ids"], e2["split_manifest_sha256"], Path(e2["checkpoint"]).resolve()
            ) != ("lwpd_e2", "test", 0, "clamp", ids, manifest_hash, CHECKPOINT.resolve()):
        raise ValueError(f"Unexpected LWPD-E2 provenance: {e2_meta_path}")
    sources = {E2: dict(archive=E2_ARCHIVE.as_posix(), metadata_path=e2_meta_path.as_posix(),
                        output_policy="clamp_then_uint8",
                        **verified_checkpoint(CHECKPOINT, e2["checkpoint_sha256"]))}
    for root, methods in ((BASELINES, ("U2Fusion", "Laplacian")), (EXTERNAL, ("SwinFusion", "MLFuse"))):
        path = root / "protocol.json"
        meta = read_json(path)
        # The historical comparison stores a digest of the split lists.
        if (meta["image_ids"], meta["offset"], meta["limit"], meta["split_manifest_sha256"]
                ) != (ids, 0, 1000, manifest["splits_sha256"]):
            raise ValueError(f"Archive uses a different test set: {path}")
        for method in methods:
            key = method.lower()
            if key not in meta["methods"]:
                raise ValueError(f"{method} absent from provenance: {path}")
            source = dict(archive=(root / key).as_posix(), metadata_path=path.as_posix(),
                          output_policy="saved_uint8_rgb_luma")
            if root == EXTERNAL:
                upstream = meta["external_baselines"][key]
                source.update(verified_checkpoint(Path(upstream["checkpoint"]), upstream["checkpoint_sha256"]),
                              upstream_output_policy=upstream["output_policy"])
            elif method == "U2Fusion":
                source.update(verified_checkpoint(BASELINES.parents[1] / "U2Fusion-main/model/model.pth", None),
                              checkpoint_provenance="local weight; historical protocol has no weight hash")
            sources[method] = source
    for source in sources.values():
        verify_images(Path(source["archive"]) / "gray", ids)
    return sources


def score_scene(pair, sources):
    optical = cv2.cvtColor(read_image(pair[0], cv2.IMREAD_COLOR), cv2.COLOR_BGR2YCrCb)[:, :, 0]
    sar = read_image(pair[1], cv2.IMREAD_GRAYSCALE)
    scene = pair[0].stem
    rows = {}
    for method, source in sources.items():
        path = Path(source["archive"]) / "gray" / f"{scene}.png"
        fused = read_image(path, cv2.IMREAD_UNCHANGED)
        if fused.dtype != np.uint8 or fused.shape != optical.shape or fused.shape != sar.shape:
            raise ValueError(f"Invalid grayscale archive image: {path}")
        row = sourcewise_pairs(fused, optical, sar)
        row.update(PSNR_O=FusionEvaluator.PSNR(fused, optical, optical),
                   PSNR_S=FusionEvaluator.PSNR(fused, sar, sar))
        for metric in SOURCE_METRICS:
            o, s = row[f"{metric}_O"], row[f"{metric}_S"]
            row[f"{metric}_O_minus_S"] = o - s if np.isfinite([o, s]).all() else float("nan")
        rows[method] = row
    return rows


def export_sourcewise(output, pairs, sources):
    ids = [pair[0].stem for pair in pairs]
    records = {method: [] for method in sources}
    for i, pair in enumerate(pairs, 1):
        for method, row in score_scene(pair, sources).items():
            records[method].append([row[field] for field in FIELDS])
        if i == 1 or i % 25 == 0:
            print(f"Archived sourcewise diagnostic: {i}/{len(pairs)}", flush=True)

    values = {method: np.asarray(rows) for method, rows in records.items()}
    common = np.isfinite(list(values.values())).all(axis=0)
    summary = {method: {} for method in values}
    comparisons, coverage = [], {}
    for j, field in enumerate(FIELDS):
        mask = common[:, j]
        n = int(mask.sum())
        coverage[field] = dict(common_count=n, invalid_by_method={
            method: [scene for scene, value in zip(ids, data[:, j]) if not np.isfinite(value)]
            for method, data in values.items()
        })
        baseline = values[E2][mask, j]
        for method, data in values.items():
            selected = data[mask, j]
            summary[method][field] = dict(mean=float(selected.mean()) if n else None,
                                          std=float(selected.std()) if n else None, common_count=n)
            if method != E2:
                delta = stats(baseline - selected)
                comparisons.append((method, field, n, delta["mean"], *(delta["ci95"] or (None, None)),
                                    delta["negative_count"], delta["positive_count"]))
    for method, data in values.items():
        directory = output / method
        directory.mkdir()
        write_csv(directory / "sourcewise_metrics.csv", ("image", *FIELDS),
                  ((scene, *row) for scene, row in zip(ids, data)))
    write_json(output / "summary.json", summary)
    write_json(output / "coverage.json", coverage)
    write_csv(output / "paired_vs_e2.csv",
              ("method", "metric", "common_count", "mean_e2_minus_method", "ci95_low", "ci95_high",
               "negative_count", "positive_count"), comparisons)
    comparison = ["# QXS-SAROPT test1000 分源诊断", "",
                  "同一行采用五种方法共同有限的场景。O 为光学，S 为 SAR。", "",
                  "| 指标 | 共同景数 | " + " | ".join(values) + " |",
                  "| --- | ---: | " + " | ".join(["---:"] * len(values)) + " |"]
    for field in FIELDS:
        means = [summary[method][field]["mean"] for method in values]
        display = " | ".join(f"{value:.5f}" if value is not None else "—" for value in means)
        comparison.append(f"| {field} | {coverage[field]['common_count']} | {display} |")
    (output / "comparison.md").write_text("\n".join(comparison) + "\n", encoding="utf-8")
    return {method: {field: data["mean"] for field, data in metrics.items() if data["mean"] is not None}
            for method, metrics in summary.items()}


def gradient_model(state):
    args = SimpleNamespace(**state["args"])
    model = DirectFusionCDDFuse("lwpd_e2")
    model.load_state_dict(state["model"], strict=True)
    model.eval()
    shared_rates = {name: PARAMETERS[name] for name in ("base_fusion", "decoder")}
    shared_groups = {name: name.split(".", 1)[0] for name, _ in model.named_parameters()
                     if name.split(".", 1)[0] in shared_rates}

    optimizer = trainer.make_optimizer(model, args)
    saved_groups = {group["group_name"]: group for group in state["optimizer"]["param_groups"]}
    names = {id(parameter): name for name, parameter in model.named_parameters()}
    groups, rates = {}, {}
    for group in optimizer.param_groups:
        name = group["group_name"]
        saved = saved_groups[name]
        if len(group["params"]) != len(saved["params"]) or saved["lr"] <= 0:
            raise ValueError(f"E2 joint optimizer group does not match the checkpoint: {name}")
        rates[name] = float(saved["lr"])
        groups.update({names[id(parameter)]: name for parameter in group["params"]})
    unused_heads = ("encoder.baseFeature.", "encoder.detailFeature.")
    active = {name for name in names.values() if not name.startswith(unused_heads)}
    if set(groups) != active or set(rates) != set(saved_groups):
        raise ValueError("E2 joint optimizer does not cover all active parameters")
    return model, {
        "E2-shared": dict(parameter_learning_rates=shared_rates, parameter_groups=shared_groups),
        "E2-joint": dict(parameter_learning_rates=rates, parameter_groups=groups),
    }


def gradient_inputs(pairs, manifest_hash):
    ids = [pair[0].stem for pair in pairs]
    archive_path = CF1_ARCHIVE / "run_metadata.json"
    archive = read_json(archive_path)
    if (len(ids), archive["scene_ids"], archive["split_manifest_sha256"], archive["offset"],
            archive["optical_probe_scales"], archive["virtual_step_doses"]
            ) != (16, ids, manifest_hash, 200, list(PROBE_SCALES), [.25, 1.]):
        raise ValueError("Original CF1 val16 protocol differs from the requested scenes or doses")
    checkpoint = verified_checkpoint(CHECKPOINT, read_json(E2_ARCHIVE / "run_metadata.json")["checkpoint_sha256"])
    with torch.serialization.safe_globals([WindowsPath]):
        state = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    args = state["args"]
    if (state["epoch"], state["stage"], state["variant"], args.get("gradient_loss", "baseline"),
            args["gradient_weight"], args["invalid_threshold"], Path(args["split_manifest"]).resolve()
            ) != (15, "joint", "lwpd_e2", "baseline", archive["gradient_weight"],
                  archive["invalid_threshold"], MANIFEST.resolve()):
        raise ValueError("Unexpected E2 checkpoint stage, split, or fusion objective")
    return state, dict(checkpoint, gradient_weight=args["gradient_weight"],
                       invalid_threshold=args["invalid_threshold"], scene_ids=ids,
                       optical_probe_scales=list(PROBE_SCALES), virtual_step_doses=[.25, 1.],
                       cf1_archive=dict(metadata_path=archive_path.as_posix(),
                                        metadata_sha256=sha256_file(archive_path),
                                        checkpoint=archive["checkpoint"],
                                        checkpoint_sha256=archive["checkpoint_sha256"]))


def register(output, protocol):
    summary_path = output / "registry_metrics.json"
    scope = f"{protocol['split'].upper()}{len(protocol['scene_ids'])}-OFFSET{protocol['offset']}"
    group = f"QXS-LWPD-E2-BASELINE-DIAGNOSTICS-V1-{scope}"
    entries = []
    for method, metrics in read_json(summary_path).items():
        source = protocol["sources"].get(method, protocol)
        provenance = {key: source[key] for key in ("checkpoint", "checkpoint_sha256") if key in source}
        entries.append(dict(id=f"{group}-{method}", comparable_group=group, dataset="QXS-SAROPT",
            split=protocol["split"], offset=protocol["offset"], sample_count=len(protocol["scene_ids"]),
            task="fusion_diagnostic", status="development_validation", method=method,
            result_dir=(output / method).as_posix(), metadata_path=(output / "run_metadata.json").as_posix(),
            split_manifest=MANIFEST.as_posix(), split_manifest_sha256=protocol["split_manifest_sha256"],
            metric_profile=protocol["metric_profile"], output_policy=protocol["output_policy"], **provenance,
            metrics=metrics, metric_source=dict(type="json_paths", path=summary_path.as_posix(),
                                                paths={key: [method, key] for key in metrics})))
    register_many(entries)


def run(stage, smoke):
    splits, manifest = manifest_pairs(DATA, MANIFEST)
    digest = sha256_file(MANIFEST)
    source_files = (Path(__file__).name, "run_dpca_sourcewise.py", "utils/fusion_metrics.py",
                    "utils/reference_metrics.py", "utils/Evaluator.py", "utils/dataset_os.py")
    protocol = dict(dataset="QXS-SAROPT", split_manifest=MANIFEST.as_posix(), split_manifest_sha256=digest)
    if stage == "sourcewise":
        pairs = splits["test"]
        ids = [pair[0].stem for pair in pairs]
        if len(ids) != 1000:
            raise ValueError("Expected the complete locked test1000")
        sources = test_archives(ids, manifest, digest)
        protocol.update(split="test", offset=0, scene_ids=ids, sources=sources,
                        metric_profile=DEFAULT_PROFILE, output_policy="archived_uint8_grayscale")
        if smoke:
            for method, row in score_scene(pairs[0], sources).items():
                print(f"Smoke {ids[0]} {method}: CC={row['CC_O']:.5f}/{row['CC_S']:.5f}, "
                      f"SSIM={row['SSIM_O']:.5f}/{row['SSIM_S']:.5f}, "
                      f"MS-SSIM={row['MS_SSIM_O']:.5f}/{row['MS_SSIM_S']:.5f}")
            return
    else:
        device = cf1.cuda_device()
        pairs = splits["val"][200:216]
        state, metadata = gradient_inputs(pairs, digest)
        model, scopes = gradient_model(state)
        source_files += ("run_ssca.py", "run_cf1_ft_attribution.py", "run_dcfd_frozen.py", "dcfd_losses.py",
                         "train_lwpd.py", "train_direct_fusion.py", "direct_fusion.py", "lwpd.py", "net.py")
        protocol.update(metadata, split="val", offset=200, sources={}, scopes=scopes, inference_precision="fp32",
                        device=device_identity(device), metric_profile="lwpd_e2_cf1_component_gradient_probe_v1",
                        output_policy="clamp_then_uint8")
    protocol["source_sha256"] = {name: sha256_file(Path(name)) for name in source_files}
    output = ROOT / ("test1000/sourcewise" if stage == "sourcewise" else "val16/offset200/gradient")
    if not smoke and output.exists():
        if read_json(output / "run_metadata.json") != protocol:
            raise FileExistsError(f"Existing run has different provenance: {output}")
        register(output, protocol)
        return

    if not smoke:
        work = output.with_name(f".{output.name}-pending-{uuid4().hex}")
        work.mkdir(parents=True)
    if stage == "sourcewise":
        summary = export_sourcewise(work, pairs, sources)
    else:
        summary = {}
        model.to(device)
        for label, settings in scopes.items():
            for name, parameter in model.named_parameters():
                parameter.requires_grad_(name in settings["parameter_groups"])
            probe = dict(protocol, **settings)
            if smoke:
                before = snapshot(model)
                grad, closure, moves = cf1.component_probe(model, pairs[0], probe, device)
                require_unchanged(before, model)
                print(f"{label} smoke {pairs[0][0].stem}: closure residual={closure[0][3]:.3g}, "
                      f"virtual steps={len(moves)}")
                for (_, direction, _, _, dot, cosine), move in zip(grad, (row for row in moves if row[0] == 1.)):
                    actual = dict(zip(cf1.MOVE_FIELDS, move))
                    print(f"  {direction}: dot={dot:+.5f}, cosine={cosine}, "
                          f"probe delta={actual['optical_probe_delta']}, "
                          f"SSIM delta={actual['optical_ssim_delta']}, "
                          f"MS-SSIM delta={actual['optical_ms_ssim_delta']}")
            else:
                summary.update(cf1.export_grad(work, model, pairs, probe, device, label=label))
        if smoke:
            return
    write_json(work / "registry_metrics.json", summary)
    write_json(work / "run_metadata.json", protocol)
    work.rename(output)
    register(output, protocol)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("sourcewise", "gradient"))
    parser.add_argument("--device", choices=("cuda",), default="cuda", help="device for the gradient probe")
    parser.add_argument("--smoke", action="store_true", help="verify one scene without writing results")
    args = parser.parse_args()
    os.chdir(Path(__file__).resolve().parent)
    run(args.stage, args.smoke)


if __name__ == "__main__":
    main()
