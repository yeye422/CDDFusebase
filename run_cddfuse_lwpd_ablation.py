"""Matched QXS pilot for the original CDDFuse and the LWPD-only replacement."""

import argparse
import os
from pathlib import Path, WindowsPath
import sys
from unittest.mock import patch
from uuid import uuid4

import torch

from cddfuse_lwpd_encoder import LWPD_REPLACEMENT_VARIANT
from e2_frozen_mechanism_inputs import cached_report, publish
from run_dcfd_frozen import device_identity, quantize, source_pair
from run_e2_aspr_pilot import summarize
from run_e2_drpr_pilot import register_many_safely
from run_e2_gradient_weight_pilot import PAIR_FIELDS
from run_e2_iccr_screen import score
from run_e2_iccr_validation import cuda_device
from run_e2_mcrl_pilot import pending
from run_qxs_reference_test1000 import DATA, read_json, write_json
from train_direct_fusion import sha256_file
import test_OS
import train_OS
from utils.dataset_os import manifest_pairs
from utils.fusion_metrics import DEFAULT_PROFILE


NAME = "cddfuse_lwpd_replacement_v1"
MODEL_ROOT = Path("models") / NAME
OUTPUT = Path("test_result") / NAME / "val64"
MANIFEST = Path("models/e2_scratch_source_interval_pilot_v1/seed42/pilot_manifest.json")
VARIANTS = {"control": "old_baseline", "lwpd": LWPD_REPLACEMENT_VARIANT}
METHODS = {"control": "Original CDDFuse (scratch)", "lwpd": "CDDFuse with LWPD-E2 decomposition only"}
TRAIN = dict(seed=42, epochs=16, phase1_epochs=4, batch_size=8, patch_size=128, lr=1e-4,
             decomp_weight=2., gradient_weight=5., stage2_gradient_weight=10., scheduler_step=20,
             scheduler_gamma=.5, min_lr=1e-6, weight_decay=0., clip_grad=.01, min_valid_fraction=.9,
             invalid_threshold=0, max_val_batches=0, save_every=4, num_workers=0)
SOURCES = (Path(__file__).name, "cddfuse_lwpd_encoder.py", "train_OS.py", "test_OS.py", "net.py", "lwpd.py",
           "run_dcfd_frozen.py", "run_e2_iccr_screen.py", "run_dpca_sourcewise.py", "run_e2_aspr_pilot.py",
           "utils/dataset_os.py", "utils/loss.py", "utils/Evaluator.py", "utils/fusion_metrics.py", "utils/reference_metrics.py")


def argv(arm):
    arguments = ["train_OS.py", "--variant", VARIANTS[arm], "--data-root", str(DATA), "--split-manifest", str(MANIFEST),
                 "--output-dir", str(MODEL_ROOT), "--run-name", arm, "--init-checkpoint", "none", "--training-policy", "all"]
    for field, value in TRAIN.items():
        arguments.extend(("--" + field.replace("_", "-"), str(value)))
    return arguments


def training_args(arm):
    with patch.object(sys, "argv", argv(arm)):
        return train_OS.parse_args()


def final_checkpoint(arm):
    return MODEL_ROOT / arm / f"epoch_{TRAIN['epochs']:03d}.pth"


def checkpoint_info(arm):
    path = final_checkpoint(arm)
    config_path = path.parent / "config.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing matched {arm} checkpoint: {path}")
    config = read_json(config_path)
    args = training_args(arm)
    # Compare every locked trainer option, including defaults. Paths and
    # output bookkeeping have their own checks or vary across arms.
    ignored = {"run_name", "output_dir", "resume", "split_manifest", "data_root"}
    expected = {name: str(value) if isinstance(value, Path) else value
                for name, value in vars(args).items() if name not in ignored}
    if (any(config.get(key) != value for key, value in expected.items())
            or Path(config["data_root"]).resolve() != DATA.resolve()
            or config["split_manifest_sha256"] != sha256_file(MANIFEST)
            or config["init_checkpoint_sha256"] is not None
            or (config["train_pairs"], config["val_pairs"], config["device"]) != (1024, 64, "cuda")):
        raise ValueError(f"Checkpoint protocol differs from the matched scratch pilot: {config_path}")
    with torch.serialization.safe_globals([WindowsPath]):
        state = torch.load(path, map_location="cpu", weights_only=True)
    saved = state["args"]
    if (state["epoch"] + 1 != TRAIN["epochs"]
            or any((str(saved[key]) if isinstance(saved.get(key), Path) else saved.get(key)) != value
                   for key, value in expected.items())):
        raise ValueError(f"Unexpected final checkpoint settings: {path}")
    return dict(checkpoint=path.as_posix(), checkpoint_sha256=sha256_file(path),
                config=config_path.as_posix(), config_sha256=sha256_file(config_path))


def train(arm):
    path = final_checkpoint(arm)
    if not path.is_file():
        with patch.object(sys, "argv", argv(arm)):
            train_OS.main()
    record = checkpoint_info(arm)
    folder = path.parent
    register_many_safely([dict(
        id=f"QXS-CDDFUSE-LWPD-REPLACEMENT-V1-TRAIN-{arm}", comparable_group="QXS-CDDFUSE-LWPD-REPLACEMENT-V1-TRAIN",
        method=METHODS[arm], task="training", status="training_complete", dataset="QXS-SAROPT", split="train", offset=0,
        sample_count=1024, split_manifest=MANIFEST.as_posix(), split_manifest_sha256=sha256_file(MANIFEST),
        checkpoint=record["checkpoint"], checkpoint_sha256=record["checkpoint_sha256"], metadata_path=record["config"],
        result_dir=folder.as_posix(), raw_metrics=(folder / "history.csv").as_posix(), metrics={},
        notes="Matched scratch train1024, fixed epoch 16, original CDDFuse two-phase QXS losses.",
    )])


@torch.inference_mode()
def evaluate(record, pairs):
    with torch.serialization.safe_globals([WindowsPath]):
        models, variant = test_OS.load_variant_models(Path(record["checkpoint"]), "cuda")
    results = []
    for index, pair in enumerate(pairs, 1):
        _, sar, color, tensors = source_pair(pair, "cuda")
        fused, _ = test_OS.forward_variant(models, variant, *tensors)
        results.append(score(quantize(fused), color[:, :, 0], sar))
        if index == 1 or index % 16 == 0:
            print(f"{variant}: {index}/{len(pairs)}", flush=True)
    return results


def validation_entries(record):
    group = "QXS-CDDFUSE-LWPD-REPLACEMENT-V1-VAL64"
    summary = OUTPUT / "registry_metrics.json"
    return [dict(
        id=f"{group}-{arm}", comparable_group=group, method=METHODS[arm], task="validation", status="validation_complete",
        dataset="QXS-SAROPT", split="val", offset=0, sample_count=len(record["scene_ids"]), selected_scene_ids=record["scene_ids"],
        split_manifest=record["split_manifest"], split_manifest_sha256=record["split_manifest_sha256"],
        checkpoint=record["checkpoints"][arm]["checkpoint"], checkpoint_sha256=record["checkpoints"][arm]["checkpoint_sha256"],
        metadata_path=(OUTPUT / "run_metadata.json").as_posix(), metric_profile=DEFAULT_PROFILE,
        output_policy=record["output_policy"], result_dir=(OUTPUT / arm).as_posix(), raw_metrics=(OUTPUT / arm / "metrics.csv").as_posix(),
        metrics=metrics, metric_source=dict(type="json_paths", path=summary.as_posix(), paths={key: [arm, key] for key in metrics}),
    ) for arm, metrics in read_json(summary).items()]


def validate(pairs, device):
    missing = [arm for arm in VARIANTS if not final_checkpoint(arm).is_file()]
    if missing:
        lines = ["配对评测需要两个组的第 16 轮权重。"]
        for arm in VARIANTS:
            status = "已就绪" if arm not in missing else "缺少"
            lines.append(f"  {status} {arm}  {final_checkpoint(arm)}")
        for arm in missing:
            path = final_checkpoint(arm)
            if path.parent.is_dir() and any(path.parent.iterdir()):
                lines.append(f"{arm} 已有训练产物。请先确认训练是否仍在运行，或处理该组的中断后再评测。")
            else:
                lines.append(f'"{sys.executable}" {Path(__file__).name} train --arm {arm} --device cuda')
        raise SystemExit("\n".join(lines))
    checkpoints = {arm: checkpoint_info(arm) for arm in VARIANTS}
    ids = [pair[0].stem for pair in pairs]
    protocol = dict(checkpoints=checkpoints, split_manifest=MANIFEST.as_posix(), split_manifest_sha256=sha256_file(MANIFEST),
                    metric_profile=DEFAULT_PROFILE, output_policy="clamp_then_uint8", inference_precision="fp32_no_tf32",
                    inference_size="native", device=device_identity(device))
    if not cached_report(OUTPUT, protocol):
        work = pending(OUTPUT)
        results = {}
        for arm, record in checkpoints.items():
            (work / arm).mkdir()
            results[arm] = evaluate(record, pairs)
        metrics = summarize(work, ids, results, [("control", "lwpd")], diagnostic_fields=(), source_metrics=PAIR_FIELDS)
        write_json(work / "registry_metrics.json", metrics)
        publish(OUTPUT, work, protocol, SOURCES, ids)
    register_many_safely(validation_entries(read_json(OUTPUT / "run_metadata.json")))
    print(OUTPUT, flush=True)


def smoke(pair, device):
    _, sar8, color, images = source_pair(pair, device)
    losses = train_OS.OpticalSARLosses().to(device)
    size = TRAIN["patch_size"]
    y, x = ((length - size) // 2 for length in images[0].shape[-2:])
    optical, sar = (image[..., y:y + size, x:x + size] for image in images)
    mask = (sar > 0).float()
    models = {}
    for arm, variant in VARIANTS.items():
        train_OS.seed_everything(TRAIN["seed"])
        models[arm] = train_OS.build_models(device, variant)
    original, candidate = models["control"], models["lwpd"]
    for key in ("decoder", "base_fuse", "detail_fuse"):
        torch.testing.assert_close(original[key].state_dict(), candidate[key].state_dict(), atol=0, rtol=0)
    for key in ("patch_embed", "encoder_level1"):
        a, b = (getattr(model["encoder"], key).state_dict() for model in (original, candidate))
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    assert not hasattr(candidate["encoder"], "baseFeature") and not hasattr(candidate["encoder"], "detailFeature")
    path = Path(f".cddfuse-lwpd-smoke-{uuid4().hex}.pth")
    try:
        for arm, model in models.items():
            args = training_args(arm)
            for phase in (1, 2):
                active = train_OS.active_names(model, phase)
                train_OS.set_train_mode(model, True, active)
                for layer in model.values():
                    layer.zero_grad(set_to_none=True)
                loss, parts = train_OS.forward_loss(model, losses, optical, sar, mask, phase, args)
                assert loss.isfinite() and parts["decomp"].isfinite()
                loss.backward()
                head = model["encoder"].lwpd if arm == "lwpd" else model["encoder"].baseFeature
                gradients = [p.grad for p in head.parameters() if p.grad is not None]
                assert gradients and all(g.isfinite().all() for g in gradients) and any(g.abs().max() > 0 for g in gradients)
                print(f"{arm} phase {phase}: loss={loss.item():.6f}, decomposition gradients verified", flush=True)
            with torch.no_grad():
                for layer in model.values():
                    layer.eval()
                variant = "original" if arm == "control" else VARIANTS[arm]
                expected, _ = test_OS.forward_variant(model, variant, *images)
                with path.open("wb") as stream:
                    torch.save(dict(args={"variant": VARIANTS[arm]}, CDDF_Encoder=model["encoder"].state_dict(),
                                    CDDF_Decoder=model["decoder"].state_dict(), BaseFuseLayer=model["base_fuse"].state_dict(),
                                    DetailFuseLayer=model["detail_fuse"].state_dict()), stream)
                loaded, detected = test_OS.load_variant_models(path, "cuda", variant)
                actual, _ = test_OS.forward_variant(loaded, detected, *images)
                torch.testing.assert_close(expected, actual, atol=0, rtol=0)
                metrics, _, _ = score(quantize(actual), color[:, :, 0], sar8)
                assert len(metrics) == 14
    finally:
        path.unlink(missing_ok=True)
    print(f"CUDA smoke passed on scene {pair[0].stem}: shared initialization, both loss stages, checkpoint dispatch, 14-metric scoring.")


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke", "train", "val"))
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--arm", choices=VARIANTS, default="lwpd")
    options = parser.parse_args()
    cuda = cuda_device(options.device)
    splits, _ = manifest_pairs(DATA, MANIFEST)
    if (len(splits["train"]), len(splits["val"])) != (1024, 64):
        raise ValueError("Unexpected matched QXS pilot split")
    if options.stage == "smoke":
        smoke(splits["val"][0], cuda)
    elif options.stage == "train":
        train(options.arm)
    else:
        validate(splits["val"], cuda)
