"""Standalone R1 validation. Never enters the training loop or writes to its output tree."""

import argparse
import hashlib
import json
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
import run_cddfuse_ratio_p4d2_resume as resume

exp, d = resume.exp, resume.d
p = d.p
OUT = Path("test_result/r1_preview_v1")


def subset(ids, n):
    if len(ids) != 160 or len(set(ids)) != 160:
        raise ValueError("Wrong P4-D2 validation cohort")
    # Evenly spaced strata over sorted IDs instead of the first n.
    return [ids[int((j + 0.5) * len(ids) / n)] for j in range(n)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epoch", choices=(5, 6, 7), type=int, default=6)
    parser.add_argument("--cohort", choices=("dev", "confirm"), default="dev")
    parser.add_argument("--count", choices=(32, 160), type=int, default=32)
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=2)
    parser.add_argument("--device", choices=["cuda"], default="cuda")
    parser.add_argument("--metric-profile", choices=["paper"], default="paper")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    device = exp.cuda_device(args.device)
    spec = exp.read(resume.ROOT / "protocol.json")
    if (
        hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
        != resume.LOCK
        or p.sha(p.MANIFEST) != p.SPLIT_SHA
    ):
        raise ValueError("Training protocol or validation split changed")
    m = p.read(p.MANIFEST)
    cohort = spec["cohorts"][args.cohort]
    ids = ["4666"] if args.smoke else subset(cohort, args.count)
    if not set(ids) <= set(m["splits"]["val"]):
        raise ValueError("Expected validation scenes only")
    resume.check_checkpoint("R1", args.epoch)
    path = d.ckpt(resume.ROOT, "R1", args.epoch)
    h = p.sha(path)
    token = hashlib.sha256(
        (h + p.sha(__file__) + resume.LOCK + args.cohort + json.dumps(ids)).encode()
    ).hexdigest()[:12]
    output = OUT / (
        ("smoke_" + uuid4().hex[:12])
        if args.smoke
        else f"e{args.epoch}_{args.cohort}_{len(ids)}_{token}"
    )
    if not output.exists():
        work = p.stage_dir(output)
        cache = resume.DEST / "direct_rgb" / f"e{args.epoch}_{args.cohort}" / "R1"
        if not args.smoke and (cache / "raw.json").is_file():
            raw = p.read(cache / "raw.json")
            if raw["ids"] != cohort or raw["checkpoint"] != h:
                raise ValueError("Mismatched cached scores")
            raw["ids"] = ids
            rgb = cache / "rgb"
            print("Reusing completed R1 scores:", cache)
        else:
            print("Validating R1 only:", path, len(ids), "scenes", flush=True)
            d.score_arm(work / "direct", path, ids, m, args.workers, device)
            raw = p.read(work / "direct" / "raw.json")
            rgb = work / "direct" / "rgb"
        scores = exp.unpack(raw, ids, h)
        (work / "R1").mkdir()
        means = d.summarize(
            work, ids, {"R1": scores}, [], diagnostic_fields=(), source_metrics=p.EXTRA
        )
        p.write(work / "registry_metrics.json", means)
        (work / "preview").mkdir()
        for i in ids:
            op, sp = p.image_pair(m, i)
            panels = [
                cv2.imread(str(op)),
                cv2.cvtColor(cv2.imread(str(sp), 0), cv2.COLOR_GRAY2BGR),
                cv2.imread(str(rgb / f"{i}.png")),
            ]
            if not cv2.imwrite(str(work / "preview" / f"{i}.png"), np.hstack(panels)):
                raise RuntimeError("Failed to save preview")
        p.write(
            work / "selected_split_manifest.json",
            dict(
                dataset="QXS-SAROPT",
                source_manifest_sha256=p.SPLIT_SHA,
                optical_dir=m["optical_dir"],
                sar_dir=m["sar_dir"],
                splits=dict(train=[], val=ids, test=[]),
            ),
        )
        p.write(
            work / "run_metadata.json",
            dict(
                epoch=args.epoch,
                cohort=args.cohort,
                scene_ids=ids,
                device=d.device_identity(device),
                checkpoint=path.as_posix(),
                checkpoint_sha256=h,
                metric_profile="paper",
                output_policy="saved_rgb_uint8_then_y",
                rgb_root=(
                    output / "direct" / "rgb" if rgb.parent == work / "direct" else rgb
                ).as_posix(),
                common_counts={
                    k: len(ids) - len(v)
                    for k, v in p.read(work / "excluded_scene_ids.json").items()
                },
            ),
        )
        work.rename(output)
    means = p.read(output / "registry_metrics.json")["R1"]
    print(output.resolve(), flush=True)
    print(
        "  ".join(
            f"{k}={means[k]:.6f}" if k in means else f"{k}=NA" for k in d.METRICS
        ),
        flush=True,
    )
    if args.smoke:
        return
    manifest = output / "selected_split_manifest.json"
    group = f"QXS-R1-PREVIEW-E{args.epoch}-{args.cohort.upper()}-{token}"
    d.register_many(
        [
            dict(
                id=group + "-R1",
                comparable_group=group,
                method="R1 direct",
                task="diagnostic",
                status="validation_complete",
                dataset="QXS-SAROPT",
                split="val",
                offset=0,
                sample_count=len(ids),
                split_manifest=manifest.as_posix(),
                split_manifest_sha256=p.sha(manifest),
                checkpoint=path.as_posix(),
                checkpoint_sha256=h,
                result_dir=(output / "R1").as_posix(),
                raw_metrics=(output / "R1" / "metrics.csv").as_posix(),
                metadata_path=(output / "run_metadata.json").as_posix(),
                metrics=means,
                metric_profile="paper",
                output_policy="saved_rgb_uint8_then_y",
                metric_source=dict(
                    type="json_paths",
                    path=(output / "registry_metrics.json").as_posix(),
                    paths={k: ["R1", k] for k in means},
                ),
            )
        ]
    )


if __name__ == "__main__":
    main()
