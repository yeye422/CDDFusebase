"""Matched test1000: archived original E16 vs original architecture with R5 E16."""

import argparse
import csv
import hashlib
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
import torch
import build_five_method_test1000_comparison as five
import rescore_qxs_test1000_rgb_paper as archive
import run_cddfuse_paths_p5a as a
from run_cddfuse_paths_p5a import exp, d, p
from run_e2_reverse_readout_test1000 import KINDS, write_images
from run_qxs_reference_test1000 import verify_images

ROOT = archive.ROOT / "test_result/cddfuse_r5_e16_rgb_paper_test1000_v1"
BASE = archive.MATCHED_ARCHIVES["control"].parent
CSV = archive.MATCHED_OUTPUT / "control/metrics.csv"
R5 = d.ckpt(exp.ROOT, "R5", 16)
SHA = "1a35f923c57bb1506f175aa911660ab96b477ce7bb5531362df369fc6af4f62a"
LABELS = {"control": "原版 CDDFuse E16", "R5": "原版 CDDFuse + R5 E16"}
EXTRA = ("MI_O", "MI_S", "SSIM_O", "SSIM_S")


def plan(device):
    if (
        p.sha(p.MANIFEST) != p.SPLIT_SHA
        or p.sha(CSV)
        != "6a5eae0d8cb0bf874e27e4ddc6ceb9af18f0f4d7bf4b06757586ee7b098a34c3"
    ):
        raise ValueError("Changed test split or baseline scores")
    pairs, m = d.manifest_pairs(p.DATA, p.MANIFEST)
    ids = [x.stem for x, _ in pairs["test"]]
    if (
        len(set(ids)) != 1000
        or ids != m["splits"]["test"]
        or tuple(d.METRICS) != tuple(archive.PaperEvaluator.METRIC_NAMES)
    ):
        raise ValueError("Expected locked test1000 and 14 paper metrics")
    meta = p.read(archive.MATCHED_OUTPUT / "run_metadata.json")
    control = archive.verify_checkpoints(
        {"control": BASE / "rgb"}, archive.MATCHED_MODELS, ids, p.SPLIT_SHA
    )
    if (
        meta["scene_ids"],
        meta["metric_profile"],
        meta["output_policy"],
        meta["split_manifest_sha256"],
        meta["checkpoints"]["control"],
    ) != (ids, "paper", archive.POLICY, p.SPLIT_SHA, control["control"]):
        raise ValueError("Wrong RGB control archive")
    for kind in KINDS:
        verify_images(BASE / kind, ids)
    with CSV.open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if [v["image"] for v in rows] != ids + ["mean", "std"]:
        raise ValueError("Baseline order")
    scores = {row["image"]: [float(row[k]) for k in d.METRICS] for row in rows[:-2]}
    state = exp.check_checkpoint("R5", 16, SHA)
    if (
        state["args"]["variant"] != "old_baseline"
        or state["args"]["phase1_epochs"] != 4
    ):
        raise ValueError("Wrong R5 architecture")
    control["R5"] = dict(checkpoint=R5.as_posix(), checkpoint_sha256=SHA)
    files = [
        __file__,
        a.__file__,
        archive.__file__,
        d.__file__,
        p.__file__,
        "test_OS.py",
        "net.py",
        "train_OS.py",
        "utils/Evaluator.py",
        "run_e2_reverse_readout_test1000.py",
        "run_dcfd_frozen.py",
        "run_e2_aspr_pilot.py",
    ]
    spec = dict(
        split="test",
        scene_ids=ids,
        split_manifest=p.MANIFEST.as_posix(),
        split_manifest_sha256=p.SPLIT_SHA,
        metric_profile="paper",
        output_policy=archive.POLICY,
        conversion="cv2.COLOR_BGR2YCrCb[:, :, 0]",
        checkpoints=control,
        control_scores=CSV.as_posix(),
        control_sha=p.sha(CSV),
        control_images=BASE.as_posix(),
        device=d.device_identity(device),
        opencv=cv2.__version__,
        numpy=np.__version__,
        code={Path(f).name: p.sha(f) for f in files},
    )
    return pairs["test"], scores, state, spec


def diagnostics(y, o, s, vec):
    ev = archive.PaperEvaluator
    v = [ev._mutual_information_bits(z, y) for z in (o, s)] + [
        ev._ssim_pair(z, y) for z in (o, s)
    ]
    np.testing.assert_allclose(
        [sum(v[:2]), np.mean(v[2:])],
        [vec[d.METRICS.index(k)] for k in ("MI", "SSIM")],
        atol=1e-6,
        rtol=0,
    )
    return list(map(float, v))


@torch.inference_mode()
def scene(pair, models, work, baseline):
    i = pair[0].stem
    optical, sar, col, tensors = d.source_pair(pair, models["device"])
    img = d.quantize(a.forward_variant(models["R5"], "original", *tensors)[0])
    write_images(work / "R5", i, img, optical, sar, col)
    bgr, expected = a.compose_rgb_y(img, col)
    path = work / "R5" / "rgb" / (i + ".png")
    vec = p.score_one(path, pair, hashlib.sha256(expected.tobytes()).hexdigest())[0]
    src = BASE / "rgb" / (i + ".png")
    y0 = archive.rgb_y(src)
    if "control" in models:
        old = d.quantize(a.forward_variant(models["control"], "original", *tensors)[0])
        np.testing.assert_array_equal(
            a.compose_rgb_y(old, col)[0], cv2.imread(str(src))
        )
        np.testing.assert_allclose(
            archive.PaperEvaluator.metric_vector(y0, col[:, :, 0], sar),
            baseline,
            rtol=1e-6,
            atol=1e-7,
            equal_nan=True,
        )
    return dict(
        scores=[float(v) if np.isfinite(v) else None for v in vec],
        control=diagnostics(y0, col[:, :, 0], sar, baseline),
        R5=diagnostics(archive.rgb_y(path), col[:, :, 0], sar, vec),
        hashes={k: p.sha(work / "R5" / k / (i + ".png")) for k in KINDS},
        baseline_rgb=p.sha(src),
    )


def compare(work, ids, results):
    means = d.summarize(
        work,
        ids,
        results,
        [("control", "R5")],
        diagnostic_fields=(),
        source_metrics=EXTRA,
    )
    p.write(work / "summary.json", means)
    lines = [
        "# 原版 CDDFuse 与 R5 E16",
        "",
        f"共同测试清单 {len(ids)} 景，存档 RGB 回读 Y。差值为 R5 减原版。",
        "",
        "|指标|共同景数|原版|R5|差值|配对 95% 区间|R5 胜景|",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    with (work / "paired_comparison.csv").open(encoding="utf-8-sig") as fh:
        for j, row in enumerate(csv.DictReader(fh)):
            name = row["metric"]
            if int(row["common_count"]) == 0:
                continue
            x, y = [
                np.asarray([(*v[0], *v[1])[j] for v in results[k]], float)
                for k in LABELS
            ]
            valid = np.isfinite(x) & np.isfinite(y)
            wins = int(((y < x if name == "Nabf" else y > x) & valid).sum())
            lo, hi = row["ci_low"], row["ci_high"]
            interval = f"[{float(lo):+.5f}, {float(hi):+.5f}]" if lo and hi else "—"
            lines.append(
                f"|{name}|{valid.sum()}|{x[valid].mean():.5f}|{y[valid].mean():.5f}|{(y-x)[valid].mean():+.5f}|{interval}|{wins}|"
            )
    (work / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf8")


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=["check", "smoke", "all"])
    cli.add_argument("--metric-profile", choices=["paper"], required=True)
    cli.add_argument("--device", choices=["cuda"], required=True)
    args = cli.parse_args()
    cv2.setNumThreads(1)
    device = d.cuda_device(args.device)
    pairs, baseline, state, spec = plan(device)
    smoke = args.mode == "smoke"
    if smoke:
        pairs = pairs[:1]
        spec.update(scene_ids=[pairs[0][0].stem], smoke=True)
    ids = spec["scene_ids"]
    token = a.digest(spec)
    out = ROOT / ("smoke_" + uuid4().hex[:10] if smoke else token[:12])
    print(out, flush=True)
    if args.mode == "check":
        return
    if not out.exists():
        work = out.with_name("." + out.name + "-pending")
        work.mkdir(parents=True, exist_ok=True)
        (work / "control").mkdir(exist_ok=True)
        (work / "cache").mkdir(exist_ok=True)
        for k in KINDS:
            (work / "R5" / k).mkdir(parents=True, exist_ok=True)
        models = {"device": device}
        for k in LABELS if smoke else ["R5"]:
            models[k] = d.train.build_models(device, "old_baseline")
            saved = (
                state
                if k == "R5"
                else d.load_state(Path(spec["checkpoints"][k]["checkpoint"]))
            )
            d.train.load_model_weights(models[k], saved)
            for model in models[k].values():
                model.eval().requires_grad_(False)
        results = {k: [] for k in LABELS}
        for n, pair in enumerate(pairs, 1):
            i = pair[0].stem
            cache = work / "cache" / (i + ".json")
            if not cache.exists():
                row = scene(pair, models, work, baseline[i])
                tmp = cache.with_suffix(".tmp")
                p.write(tmp, dict(token=token, scene=i, **row))
                tmp.replace(cache)
            row = p.read(cache)
            if (
                row["token"] != token
                or row["scene"] != i
                or row["baseline_rgb"] != p.sha(BASE / "rgb" / (i + ".png"))
                or any(
                    p.sha(work / "R5" / k / (i + ".png")) != row["hashes"][k]
                    for k in KINDS
                )
            ):
                raise ValueError("Invalid cache " + i)
            results["control"].append((baseline[i], row["control"], ()))
            results["R5"].append((row["scores"], row["R5"], ()))
            if n == 1 or n % 25 == 0:
                print(n, len(ids), flush=True)
        for kind in KINDS:
            verify_images(work / "R5" / kind, ids)
        compare(work, ids, results)
        p.write(
            work / "run_metadata.json",
            dict(
                spec,
                protocol=token,
                artifacts={
                    x.relative_to(work).as_posix(): p.sha(x)
                    for x in work.rglob("*")
                    if x.is_file() and x.name != "run_metadata.json"
                },
            ),
        )
        work.rename(out)
    if not smoke:
        meta = p.read(out / "run_metadata.json")
        if meta["protocol"] != token or any(
            p.sha(out / f) != h for f, h in meta["artifacts"].items()
        ):
            raise ValueError("Result changed")
        five.main()
        archive.register_results(
            out,
            ids,
            p.SPLIT_SHA,
            spec["checkpoints"],
            p.read(out / "summary.json"),
            "QXS-R5-E16-RGB-PAPER-" + token[:12],
            LABELS,
        )
    print((out / "comparison.md").read_text(encoding="utf8"))
    print("OK", out)


if __name__ == "__main__":
    main()
