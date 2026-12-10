"""Compare 8,000 versus 1,024 training pairs with the frozen LWPD joint backend."""

import argparse
from copy import copy
import csv
import os
from pathlib import Path
from unittest.mock import patch

import torch
from filelock import FileLock

from e2_frozen_mechanism_inputs import cached_report, publish
import run_lwpd_fusion_backends as backend_run
from run_dcfd_frozen import device_identity, quantize, source_pair
from run_e2_aspr_pilot import summarize, write_csv
from run_e2_drpr_pilot import register_many_safely
from run_e2_iccr_validation import cuda_device
from run_e2_mcrl_pilot import pending
from run_qxs_reference_test1000 import METRICS, read_json, read_test_rows, write_json
from train_direct_fusion import sha256_file
from utils.dataset_os import manifest_pairs
from utils.Evaluator import PaperEvaluator


NAME = "lwpd_joint_train8000_u2560_v1"
MODELS = Path("models") / NAME
OUTPUT = Path("test_result") / NAME / "val64_paper"
ARCHIVE = backend_run.OUTPUT / "epoch_020/val64_paper"
GROUP = "QXS-LWPD-JOINT-TRAIN8000-U2560-V1"
PAIRS_PER_EPOCH = (8000, 8000, 4480)
METHODS = {
    "frozen_lwpd": "仅替换 LWPD，原版融合与解码",
    "joint1024": "联合求解，训练池 1,024 对",
    "joint8000": "联合求解，训练池 8,000 对",
}


def protocol_for(reference):
    protocol = backend_run.training_protocol(reference)
    manifest = backend_run.full.MANIFEST
    protocol.update(train_manifest=manifest.as_posix(), train_manifest_sha256=sha256_file(manifest),
                    epochs=len(PAIRS_PER_EPOCH), pairs_per_epoch=list(PAIRS_PER_EPOCH),
                    planned_updates=sum(PAIRS_PER_EPOCH) // protocol["accumulation_steps"])
    protocol["source_sha256"][Path(__file__).name] = sha256_file(Path(__file__))
    return protocol


def optimizer_updates(history):
    with history.open(encoding="utf-8-sig", newline="") as file:
        return sum(int(row["optimizer_steps"]) for row in csv.DictReader(file))


def train(model, pairs, device, protocol):
    original_epoch = backend_run.run_epoch

    def capped_epoch(front, backend, loader, optimizer, scaler, device, args):
        index = loader.generator.initial_seed() - args.seed
        capped_args = copy(args)
        capped_args.max_train_batches = PAIRS_PER_EPOCH[index] // args.batch_size
        return original_epoch(front, backend, loader, optimizer, scaler, device, capped_args)

    def register(entries):
        updates = optimizer_updates(MODELS / "joint/history.csv")
        print(f"Optimizer updates: {updates}/{protocol['planned_updates']}", flush=True)
        register_many_safely([dict(entry, id=GROUP + "-TRAIN", comparable_group=GROUP + "-TRAIN",
                                   method=METHODS["joint8000"], notes=f"实际优化器更新 {updates} 次。") for entry in entries])

    MODELS.mkdir(parents=True, exist_ok=True)
    with FileLock(str(MODELS / ".joint.lock"), timeout=0), patch.multiple(
        backend_run, MODELS=MODELS, EPOCHS=len(PAIRS_PER_EPOCH), run_epoch=capped_epoch, register_many_safely=register,
    ):
        backend_run.train("joint", model, pairs, device, protocol)


@torch.inference_mode()
def evaluate(front, pairs, device, protocol):
    ids = [optical.stem for optical, _ in pairs]
    archive_meta = read_json(ARCHIVE / "run_metadata.json")
    validation = dict(split="val", scene_ids=ids, split_manifest=backend_run.pilot.MANIFEST.as_posix(),
                      split_manifest_sha256=sha256_file(backend_run.pilot.MANIFEST), metric_profile="paper",
                      inference_precision="fp32_no_tf32", output_policy="clamp_then_uint8")
    if not cached_report(ARCHIVE, validation) or archive_meta["checkpoints"]["frozen_lwpd"] != protocol["parent"]:
        raise ValueError("Epoch-20 archive and train8000 run use different validation data or frozen parents")
    pilot_protocol = backend_run.training_protocol(protocol["parent"])
    if pilot_protocol != archive_meta["training_protocol"]:
        raise ValueError("The epoch-20 comparison was trained with a different recipe")
    with patch.multiple(backend_run, MODELS=MODELS, EPOCHS=len(PAIRS_PER_EPOCH)):
        joint, joint_record = backend_run.checkpoint("joint", protocol, device)
    records = {"frozen_lwpd": protocol["parent"], "joint1024": archive_meta["checkpoints"]["joint"],
               "joint8000": joint_record}
    meta = dict(validation, checkpoints=records, training_protocol=protocol, device=device_identity(device),
                joint8000_actual_updates=optimizer_updates(MODELS / "joint/history.csv"),
                archive_metadata=(ARCHIVE / "run_metadata.json").as_posix(),
                archive_metadata_sha256=sha256_file(ARCHIVE / "run_metadata.json"))
    if not cached_report(OUTPUT, meta):
        work = pending(OUTPUT)
        results = {arm: [] for arm in METHODS}
        for arm in METHODS:
            (work / arm).mkdir()
        for arm, old in (("frozen_lwpd", "frozen_lwpd"), ("joint1024", "joint")):
            rows = read_test_rows(ARCHIVE / old / "metrics.csv", ids)[:-2]
            results[arm] = [(tuple(float(row[m]) if row[m] else float("nan") for m in METRICS), (), ()) for row in rows]
        for index, pair in enumerate(pairs, start=1):
            _, sar, ycc, (optical, radar) = source_pair(pair, device)
            image = quantize(joint(front(optical, radar), (radar > 0).float()))
            results["joint8000"].append((PaperEvaluator.metric_vector(image, ycc[..., 0], sar), (), ()))
            if index % 8 == 0 or index == 1:
                print(f"Scored {index}/{len(ids)} scenes", flush=True)
        stats = summarize(work, ids, results, [("frozen_lwpd", "joint8000"), ("joint1024", "joint8000")],
                          diagnostic_fields=(), source_metrics=())
        write_json(work / "registry_metrics.json", stats)
        excluded = read_json(work / "excluded_scene_ids.json")
        rows = {arm: read_test_rows(work / arm / "metrics.csv", ids)[-2:] for arm in METHODS}
        write_csv(work / "comparison.csv", ("metric", "common_count", *(f"{a}_{s}" for a in METHODS for s in ("mean", "std"))),
                  ((m, len(ids) - len(excluded[m]), *(row[m] for a in METHODS for row in rows[a])) for m in METRICS))
        publish(OUTPUT, work, meta, protocol["source_sha256"], ids)
    summary = OUTPUT / "registry_metrics.json"
    group = GROUP + "-VAL64-PAPER"
    register_many_safely([dict(
        id=f"{group}-{arm}", comparable_group=group, method=METHODS[arm], task="fusion", dataset="QXS-SAROPT",
        status="development_validation", split="val", offset=0, sample_count=len(ids), selected_scene_ids=ids,
        split_manifest=validation["split_manifest"], split_manifest_sha256=validation["split_manifest_sha256"],
        checkpoint=records[arm]["checkpoint"], checkpoint_sha256=records[arm]["checkpoint_sha256"],
        metadata_path=(OUTPUT / "run_metadata.json").as_posix(), result_dir=(OUTPUT / arm).as_posix(),
        raw_metrics=(OUTPUT / arm / "metrics.csv").as_posix(), metric_profile="paper",
        output_policy=validation["output_policy"], metrics=metrics,
        metric_source=dict(type="json_paths", path=summary.as_posix(), paths={m: [arm, m] for m in metrics}),
    ) for arm, metrics in read_json(summary).items()])
    print((OUTPUT / "comparison.csv").resolve(), flush=True)


def main():
    os.chdir(Path(__file__).resolve().parent)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "val"))
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    args = parser.parse_args()
    device = cuda_device(args.device)
    models, reference = backend_run.load_reference(device)
    protocol = protocol_for(reference)
    if args.stage == "train":
        pairs, _ = manifest_pairs(backend_run.DATA, backend_run.full.MANIFEST)
        if len(pairs["train"]) != PAIRS_PER_EPOCH[0]:
            raise ValueError("Expected a training pool of exactly 8,000 QXS pairs")
        train(models["encoder"], pairs["train"], device, protocol)
    else:
        evaluate(models["encoder"], backend_run.cohort()["val"], device, protocol)


if __name__ == "__main__":
    main()
