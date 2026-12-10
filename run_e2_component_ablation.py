"""Independently restore CDDFuse Base fusion, Detail fusion, or image skip in optical-Base E2."""

import argparse
from io import BytesIO
import os
from pathlib import Path

import numpy as np
import torch

import build_five_method_test1000_comparison as five_methods
import run_e2_scratch_twostage as protocol
from compare_cddfuse_lwpd_anchor_test1000 import ANCHOR
from compare_cddfuse_lwpd_fullimage_test1000 import ANCHOR_IMAGES
from e2_base_anchor import OpticalBaseAnchoredE2
from e2_frozen_mechanism_inputs import cached_report, publish
from net import BaseFeatureExtraction, DetailFeatureExtraction
from run_dcfd_frozen import device_identity, quantize, source_pair
from run_e2_aspr_pilot import summarize, write_csv
from run_e2_drpr_pilot import register_many_safely
from run_e2_mcrl_pilot import pending
from run_e2_reverse_readout_test1000 import KINDS, write_images
from run_qxs_reference_test1000 import DATA, MANIFEST, METRICS, read_json, read_test_rows, verify_images, write_json
from train_direct_fusion import sha256_file
from utils.dataset_os import manifest_pairs
from utils.fusion_metrics import DEFAULT_PROFILE, FusionEvaluator


NAME = "e2_component_ablation_v1"
OUTPUT = Path("test_result") / NAME / "test1000"
GROUP = "QXS-E2-COMPONENT-ABLATION-V1-TEST1000"
BASELINE = "optical_base_e2"
METHODS = {
    BASELINE: "完整光学 Base LWPD-E2",
    "original_base": "仅恢复原版 Base 相加融合",
    "original_detail": "仅恢复原版 Detail 相加及 INN 融合",
    "image_skip": "仅恢复原图跳连",
}


class ComponentAblation(OpticalBaseAnchoredE2):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.variant = f"{NAME}_{arm}"
        # The unchanged modules and subsequent training RNG keep the baseline initialization.
        with torch.random.fork_rng(devices=[]):
            if arm == "original_base":
                self.base_fusion = BaseFeatureExtraction(dim=64, num_heads=8)
            elif arm == "original_detail":
                self.detail_fusion = DetailFeatureExtraction(num_layers=1)
            elif arm != "image_skip":
                raise ValueError(f"Unknown ablation {arm}")

    @property
    def uses_image_skip(self):
        return self.arm == "image_skip"

    def fuse_features(self, optical_base, optical_detail, sar_base, sar_detail):
        if self.arm == "original_base":
            fused_base = self.base_fusion(optical_base + sar_base)
        else:
            fused_base = optical_base + self.base_fusion(optical_base, sar_base)
        if self.arm == "original_detail":
            fused_detail = self.detail_fusion(optical_detail + sar_detail)
        else:
            fused_detail = self.detail_fusion(optical_detail, sar_detail, fused_base)
        return fused_base, fused_detail


class AblationExperiment(protocol.Experiment):
    save_continuation = True

    def build_model(self):
        return ComponentAblation(self.name.rsplit("/", 1)[-1])


EXPERIMENTS = {arm: AblationExperiment(
    f"{NAME}/{arm}", f"E2-COMPONENT-ABLATION-V1-{arm.upper()}", f"{NAME}_{arm}", Path(__file__).name,
    METHODS[arm], "与完整光学 Base E2 匹配训练配置，随机初始化并训练 4 轮重建和 12 轮融合。",
) for arm in METHODS if arm != BASELINE}


def matched_config(experiment, reference):
    settings = protocol.config_values(protocol.training_args(experiment))
    ignored = {"variant", "output_dir"}
    differences = [key for key, value in settings.items() if key not in ignored and reference.get(key) != value]
    if differences or reference["stage_learning_rates"] != protocol.STAGE_LEARNING_RATES:
        raise ValueError(f"Training settings differ from archived full E2: {differences}")
    return settings


def checkpoint_record(experiment, reference):
    config_path = experiment.run_dir / "config.json"
    config = read_json(config_path)
    expected = matched_config(experiment, reference)
    if any(config.get(key) != value for key, value in expected.items()) or config["total_epochs"] != protocol.TOTAL_EPOCHS:
        raise ValueError(f"Unexpected training configuration in {config_path}")
    for name, key in (("split_manifest.json", "saved_split_manifest_sha256"), ("pilot_subset.json", "pilot_subset_sha256")):
        if sha256_file(experiment.run_dir / name) != config[key] or config[key] != reference[key]:
            raise ValueError(f"Training cohort differs from full E2: {experiment.run_dir / name}")
    return dict(checkpoint=experiment.final.as_posix(), checkpoint_sha256=sha256_file(experiment.final),
                config=config_path.as_posix(), config_sha256=sha256_file(config_path))


def baseline_record(ids, split_hash, reference):
    metrics = ANCHOR / "metrics.csv"
    meta_path = ANCHOR / "reference_metadata.json"
    image_meta_path = ANCHOR_IMAGES / "run_metadata.json"
    meta, image_meta = read_json(meta_path), read_json(image_meta_path)
    record = checkpoint_record(protocol.BASE_ANCHOR, reference)
    if (meta["scene_ids"] != ids or meta["split"] != "test" or meta["offset"] != 0
            or meta["split_manifest_sha256"] != split_hash or meta["metric_profile"] != DEFAULT_PROFILE
            or meta["output_policy"] != "clamp_then_uint8" or meta["checkpoint_sha256"] != record["checkpoint_sha256"]
            or sha256_file(metrics) != meta["source_metrics_sha256"]
            or sha256_file(Path("utils/reference_metrics.py")) != meta["evaluator_sha256"]
            or sha256_file(Path("utils/Evaluator.py")) != meta["fmi_evaluator_sha256"]):
        raise ValueError("Archived full E2 scores differ from the test protocol")
    if (image_meta["selected_scene_ids"] != ids or image_meta["split_manifest_sha256"] != split_hash
            or image_meta["output_range_policy"] != "clamp" or image_meta["checkpoint_sha256"] != record["checkpoint_sha256"]):
        raise ValueError("Archived full E2 images differ from the test protocol")
    for kind in KINDS:
        verify_images(ANCHOR_IMAGES / kind, ids)
    record.update(image_archive=ANCHOR_IMAGES.as_posix(), source_metrics=metrics.as_posix(),
                  source_metrics_sha256=sha256_file(metrics), source_metadata_sha256=sha256_file(meta_path),
                  source_image_metadata_sha256=sha256_file(image_meta_path))
    rows = [(tuple(float(r[name]) if r[name] else float("nan") for name in METRICS), (), ())
            for r in read_test_rows(metrics, ids)[:-2]]
    return record, rows


def load_model(experiment, device):
    return restore_model(experiment, experiment.final, device)


def restore_model(experiment, checkpoint, device):
    # These locally trained checkpoints include the NumPy RNG state for resuming.
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if (state["epoch"] != protocol.TOTAL_EPOCHS - 1 or state["stage"] != "fusion" or state["variant"] != experiment.variant
            or {key: str(value) if isinstance(value, Path) else value for key, value in state["args"].items()}
            != protocol.config_values(protocol.training_args(experiment))):
        raise ValueError(f"Unexpected final weights in {experiment.final}")
    model = experiment.build_model()
    model.load_state_dict(state["model"])
    return model.to(device).eval()


@torch.inference_mode()
def evaluate(model, pairs, device, output):
    for kind in KINDS:
        (output / kind).mkdir(parents=True)
    results = []
    for index, pair in enumerate(pairs, 1):
        optical, sar, ycc, inputs = source_pair(pair, device)
        image = quantize(model(*inputs))
        write_images(output, pair[0].stem, image, optical, sar, ycc)
        results.append((FusionEvaluator.metric_vector(image, ycc[..., 0], sar), (), ()))
        if index == 1 or index % 50 == 0:
            print(f"{model.arm}: {index}/{len(pairs)}", flush=True)
    for kind in KINDS:
        verify_images(output / kind, [optical.stem for optical, _ in pairs])
    return results


def write_report(work, ids, results):
    # The difference is full E2 minus the variant with one component reverted.
    contrasts = [(arm, BASELINE) for arm in EXPERIMENTS]
    metrics = summarize(work, ids, results, contrasts, diagnostic_fields=(), source_metrics=())
    write_json(work / "registry_metrics.json", metrics)
    excluded = read_json(work / "excluded_scene_ids.json")
    stats = {arm: read_test_rows(work / arm / "metrics.csv", ids)[-2:] for arm in METHODS}
    write_csv(work / "comparison.csv", ("metric", "common_count", *(f"{arm}_{stat}" for arm in METHODS
              for stat in ("mean", "std"))), (
        (name, len(ids) - len(excluded[name]), *(row[name] for arm in METHODS for row in stats[arm]))
        for name in METRICS
    ))


def register(meta):
    summary_path = OUTPUT / "registry_metrics.json"
    ids = meta["scene_ids"]
    register_many_safely([dict(
        id=f"{GROUP}-{arm}", comparable_group=GROUP, task="fusion", method=METHODS[arm],
        status="reference_candidate_test", dataset="QXS-SAROPT", split="test", offset=0, sample_count=len(ids),
        selected_scene_ids=ids, split_manifest=meta["split_manifest"], split_manifest_sha256=meta["split_manifest_sha256"],
        checkpoint=meta["checkpoints"][arm]["checkpoint"], checkpoint_sha256=meta["checkpoints"][arm]["checkpoint_sha256"],
        result_dir=(OUTPUT / arm).as_posix(), metadata_path=(OUTPUT / "run_metadata.json").as_posix(),
        raw_metrics=(OUTPUT / arm / "metrics.csv").as_posix(), metric_profile=DEFAULT_PROFILE,
        output_policy=meta["output_policy"], metrics=metrics,
        notes=f"训练 8,000 对，原始图像见 {meta['checkpoints'][arm]['image_archive']}。",
        metric_source=dict(type="json_paths", path=summary_path.as_posix(), paths={name: [arm, name] for name in metrics}),
    ) for arm, metrics in read_json(summary_path).items()])
    five_methods.main()


def test1000(pairs, ids, device, reference):
    for arm, experiment in EXPERIMENTS.items():
        if not experiment.final.is_file():
            raise SystemExit(f"缺少 {arm} 第 16 轮权重 {experiment.final}，请先运行 train --arm {arm} --device cuda。")
    split_hash = sha256_file(MANIFEST)
    baseline, baseline_rows = baseline_record(ids, split_hash, reference)
    records = {BASELINE: baseline}
    for arm, experiment in EXPERIMENTS.items():
        records[arm] = dict(checkpoint_record(experiment, reference), image_archive=(OUTPUT / arm).as_posix())
    meta = dict(split="test", scene_ids=ids, split_manifest=MANIFEST.as_posix(), split_manifest_sha256=split_hash,
                checkpoints=records, metric_profile=DEFAULT_PROFILE, output_policy="clamp_then_uint8",
                inference_precision="fp32_pytorch_default", device=device_identity(device),
                cuda_matmul_tf32=torch.backends.cuda.matmul.allow_tf32, cudnn_tf32=torch.backends.cudnn.allow_tf32)
    if not cached_report(OUTPUT, meta):
        work = pending(OUTPUT)
        (work / BASELINE).mkdir()
        results = {BASELINE: baseline_rows}
        for arm, experiment in EXPERIMENTS.items():
            results[arm] = evaluate(load_model(experiment, device), pairs, device, work / arm)
        write_report(work, ids, results)
        publish(OUTPUT, work, meta, (Path(__file__).name, "run_e2_scratch_twostage.py", "train_lwpd.py",
                                    "e2_base_anchor.py", "direct_fusion.py", "net.py", "lwpd.py", "run_dcfd_frozen.py",
                                    "run_e2_reverse_readout_test1000.py", "run_e2_aspr_pilot.py", "utils/dataset_os.py",
                                    "utils/fusion_metrics.py", "utils/reference_metrics.py", "utils/Evaluator.py"), ids)
    register(read_json(OUTPUT / "run_metadata.json"))
    print((OUTPUT / "paired_comparison.csv").resolve(), flush=True)


def smoke(pair, device):
    _, sar_image, ycc, inputs = source_pair(pair, device)
    optical, sar = (image[..., :64, :64] for image in inputs)
    valid = (sar > 0).float()
    submodules = ("encoder", "decoder", "lwpd", "base_fusion", "detail_fusion")
    protocol.trainer.set_seed(42)
    full = OpticalBaseAnchoredE2().to(device)
    losses = protocol.trainer.DirectFusionLosses().to(device)
    for arm, experiment in EXPERIMENTS.items():
        protocol.trainer.set_seed(42)
        model = experiment.build_model().to(device)
        replaced = {"original_base": "base_fusion", "original_detail": "detail_fusion"}.get(arm)
        for name in submodules:
            if name != replaced:
                torch.testing.assert_close(getattr(model, name).state_dict(), getattr(full, name).state_dict(), atol=0, rtol=0)
        args = protocol.training_args(experiment)
        optimizer = protocol.trainer.make_optimizer(model, args)
        for reconstruction in (True, False):
            protocol.configure(model, optimizer, args, reconstruction)
            forward = protocol.reconstruction_forward if reconstruction else protocol.trainer.forward_losses
            model.zero_grad(set_to_none=True)
            loss, _ = forward(model, losses, optical, sar, valid, args)
            loss.backward()
            if not torch.isfinite(loss) or any(not p.grad.isfinite().all() for p in model.parameters() if p.grad is not None):
                raise FloatingPointError(f"Non-finite {arm} smoke loss or gradient")
        checkpoint = BytesIO()
        scaler = protocol.trainer.GradScaler(enabled=False)
        continuation = {"numpy": np.random.get_state()}
        protocol.trainer.save_checkpoint(checkpoint, protocol.TOTAL_EPOCHS - 1, "fusion", model, optimizer,
                                         scaler, args, float(loss.detach()), continuation=continuation)
        checkpoint.seek(0)
        restored = restore_model(experiment, checkpoint, device)
        with torch.inference_mode():
            image = quantize(restored(*inputs))
            metric_vector = FusionEvaluator.metric_vector(image, ycc[..., 0], sar_image)
            if len(metric_vector) != len(METRICS):
                raise ValueError(f"Unexpected metric vector for {arm}")
        print(f"{arm}: shared initialization, both phases, checkpoint reload, and scoring verified", flush=True)


def main():
    os.chdir(Path(__file__).resolve().parent)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "test1000", "smoke"))
    parser.add_argument("--arm", choices=("all", *EXPERIMENTS), default="all")
    parser.add_argument("--resume", action="store_true", help="Resume one interrupted training arm")
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    args = parser.parse_args()
    if (args.stage != "train" and args.arm != "all") or (args.resume and (args.stage != "train" or args.arm == "all")):
        parser.error("--arm selects a training arm, and --resume requires one specific training arm")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    device = torch.device(args.device)
    reference = read_json(protocol.BASE_ANCHOR.run_dir / "config.json")
    for experiment in EXPERIMENTS.values():
        matched_config(experiment, reference)
    if args.stage == "train":
        selected = EXPERIMENTS if args.arm == "all" else (args.arm,)
        for arm in selected:
            experiment = EXPERIMENTS[arm]
            if experiment.final.is_file():
                checkpoint_record(experiment, reference)
            protocol.train(experiment, resume=args.resume)
        return
    pairs, manifest = manifest_pairs(DATA, MANIFEST)
    ids = manifest["splits"]["test"]
    if (len(ids) != 1000 or [pair[0].stem for pair in pairs["test"]] != ids
            or set(ids) & (set(manifest["splits"]["train"]) | set(manifest["splits"]["val"]))):
        raise ValueError("Unexpected QXS test1000 cohort")
    if args.stage == "smoke":
        baseline_record(ids, sha256_file(MANIFEST), reference)
        smoke(pairs["val"][0], device)
    else:
        test1000(pairs["test"], ids, device, reference)


if __name__ == "__main__":
    main()
