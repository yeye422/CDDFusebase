"""Frozen E16 optical path interventions. No training or checkpoint updates."""

import argparse
import hashlib
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
import torch

import run_e16_dominance as dom
import run_cddfuse_stage_audit as stage
from run_cddfuse_stage_audit import a, d, p, train, save_once
from run_cddfuse_p6a import selected

ROOT = Path("test_result/e16_optical_paths_v1")
DOM = dom.ROOT / "24c16775dc9b"
LOCK = "ed8ab8fc11703726d62121684c1fc07d0209b51f556c9ab8ecadf020c748d2ec"
ARMS = dom.ARMS
DOSES = (1.0, 0.5)
ROUTES = ("base", "detail", "joint")
LAYERS = ("encoder", "add", "fuse", *stage.STAGES[3:-2])
STEP = 0.05


def protocol(device, cohort, smoke):
    meta = p.read(dom.verified(DOM / "run_metadata.json", LOCK))

    def locked(name):
        return dom.verified(DOM / name, meta["artifacts"][name])

    prior = p.read(locked("plan.json"))
    if (
        prior["smoke"]
        or a.digest(prior) != meta["protocol"]
        or prior["split_manifest_sha256"] != p.SPLIT_SHA
    ):
        raise ValueError("Wrong E16 reference")
    manifest = p.read(dom.verified(p.MANIFEST, p.SPLIT_SHA))
    refs = {}
    if cohort == "test1000":
        ids = manifest["splits"]["test"]
        if prior["ids"] != ids or len(set(ids)) != 1000:
            raise ValueError("Wrong archive split")
        for row in dom.table(locked("by_scene.csv")):
            refs[row["scene"], row["arm"]] = row
        split = "test"
    else:
        split = "val"
        plan = p.read(stage.OUT / "6989a039d018_dev64" / "plan.json")
        if (
            a.digest(plan)
            != "6989a039d01837b759304c33e0162ee79dc852c01bdf16519ce7ecd482c215c7"
        ):
            raise ValueError("Dev cohort drift")
        ids = plan["ids"]
        if len(set(ids)) != 64 or not set(ids) <= set(manifest["splits"]["val"]):
            raise ValueError("Wrong dev split")
    if smoke:
        ids = ids[:1]
    source_meta = p.read(dom.verified(dom.INPUT / "run_metadata.json", dom.INPUT_SHA))
    name = split + ".csv"
    mass = {
        r["scene"]: float(r["G_s_mass"])
        for r in dom.table(
            dom.verified(dom.INPUT / name, source_meta["artifacts"][name])
        )
    }
    files = {}
    hashes = {}
    for i in ids:
        paths = p.image_pair(manifest, i)
        if split == "test":
            paths = (
                *paths,
                *(Path(folder) / (i + ".png") for folder in prior["rgb_dirs"]),
            )
            if any(float(refs[i, k]["G_s_mass"]) != mass[i] for k in ARMS):
                raise ValueError("Unmatched source metadata")
        files[i] = paths
        hashes[i] = [p.sha(f) for f in paths]
        expected = prior["input_hashes"][i] if split == "test" else plan["inputs"][i]
        if hashes[i] != expected:
            raise ValueError("Changed inputs " + i)
    models = {}
    for k in ARMS:
        ck = prior["checkpoints"][k]
        path = dom.verified(Path(ck["checkpoint"]), ck["checkpoint_sha256"])
        state = d.load_state(path)
        if state["epoch"] != 15 or state["args"]["variant"] != "old_baseline":
            raise ValueError("Wrong E16 architecture")
        net = train.build_models(device, "old_baseline")
        train.load_model_weights(net, state)
        for mod in net.values():
            mod.eval().requires_grad_(False)
        models[k] = net
    spec = dict(
        cohort=cohort,
        split=split,
        ids=ids,
        smoke=smoke,
        hashes=hashes,
        archive=LOCK,
        checkpoints=prior["checkpoints"],
        device=d.device_identity(device),
        metric_profile="paper",
        output_policy=prior["output_policy"],
        input_manifest_sha256=p.SPLIT_SHA,
        step=STEP,
        doses=list(DOSES),
        code={
            Path(f).name: p.sha(f)
            for f in (
                __file__,
                dom.__file__,
                stage.__file__,
                p.__file__,
                a.__file__,
                d.__file__,
                "net.py",
                "train_OS.py",
                "run_dcfd_frozen.py",
                "utils/Evaluator.py",
                "diagnose_lwpd_e2_gate_causality.py",
            )
        },
    )
    return spec, files, models, refs, mass, manifest


def probe(o, s, mask):
    # Remove 25% of the local optical residual. The SAR counterfactual receives
    # the same signed change at the same pixels without changing valid support.
    high = o.astype(float) - cv2.GaussianBlur(o.astype(float), (0, 0), 1.6)
    change = -0.25 * high
    keep = mask & (s > 0) & (s + change >= 1) & (s + change <= 255)
    dx = np.where(keep, change, 0.0)
    if np.count_nonzero(abs(dx) > 1e-4) >= p.MIN_REGION:
        return dx / 255.0
    return None


def gain(z, dx):
    return float(np.linalg.norm(z) / np.linalg.norm(dx))


def projection(z, dx):
    return float(np.sum(z * dx) / np.sum(dx**2))


def cancel(residual, dx):
    total = residual + dx
    return dict(
        residual_proj=projection(residual, dx),
        residual_gain=gain(residual, dx),
        logit_proj=projection(total, dx),
        logit_gain=gain(total, dx),
        cancellation=1 - gain(total, dx) / (1 + gain(residual, dx)),
    )


def stack_rms(parts):
    return torch.stack([x.square().mean() for x in parts]).mean().sqrt()


def trace_path(dec, o, codes, sums, fused, ref, changed, added, ff, j):
    active = (0, 1) if j == 2 else (j,)
    alt = stage.trace(dec, o, [ff[h] if h in active else fused[h] for h in range(2)])
    levels = [
        stack_rms([after[h] - before[h] for h in active])
        for before, after in ((codes, changed), (sums, added), (fused, ff))
    ]
    levels.extend(stage.rms(alt[n] - ref[n]) for n in LAYERS[3:])
    return torch.stack(levels), alt["conv2"], alt["sigmoid"]


def spatial(models, o, codes, fused, normal):
    # Constant-channel offsets are preserved. Both encoders and SAR stay fixed.
    def weaken(t):
        return t - STEP * (t - t.mean((-2, -1), keepdim=True))

    weak = [
        models[name + "_fuse"](weaken(codes[0][j]) + codes[1][j])
        for j, name in enumerate(ROUTES[:2])
    ]

    def out(pair):
        return a.array(models["decoder"](o, *pair)[0])

    y = a.array(normal["sigmoid"])
    z = a.array(models["decoder"].sigmoid(normal["conv2"] + weaken(o)))
    vals = {
        "base": out([weak[0], fused[1]]),
        "detail": out([fused[0], weak[1]]),
        "joint": out(weak),
        "skip": z,
    }
    return {k + "_mae_dn": float(255 * np.abs(v - y).mean()) for k, v in vals.items()}


def run_probe(models, o, x, codes, sums, fused, ref, dx, col, y0):
    dec = models["decoder"]
    delta = torch.as_tensor(dx, dtype=o.dtype, device=o.device)[None, None]
    y = a.array(ref["sigmoid"])
    result = {}
    stages = {}
    for label, src in enumerate((o, x)):
        shifted = src + delta
        if bool(((shifted < 0) | (shifted > 1)).any()):
            raise ValueError("Out of range")
        real = a.array(shifted - src)
        np.testing.assert_allclose(real, dx, rtol=0, atol=1e-7)
        changed = models["encoder"](shifted)[:2]
        added = [changed[j] + codes[1 - label][j] for j in range(2)]
        ff = [models[k + "_fuse"](added[j]) for j, k in enumerate(ROUTES[:2])]
        for j, route in enumerate(ROUTES):
            levels, logit, output = trace_path(
                dec, o, codes[label], sums, fused, ref, changed, added, ff, j
            )
            stages[label, route] = levels.cpu().double().numpy() / np.sqrt(
                np.mean(real**2)
            )
            diff = a.array(output) - y
            key = ("O" if label == 0 else "S") + "_" + route
            result[key + "_proj"] = projection(diff, real)
            result[key + "_gain"] = gain(diff, real)
            result[key + "_logit_proj"] = projection(
                a.array(logit - ref["conv2"]), real
            )
            if label == 0 and j == 2:
                residual = a.array(logit - ref["conv2"])
                result.update(cancel(residual, real))
                skip = a.array(dec.sigmoid(ref["conv2"] + shifted)) - y
                full = dec.sigmoid(logit + shifted)
                total = a.array(full) - y
                for n, z in (
                    ("skip_only", skip),
                    ("total", total),
                    ("interaction", total - skip - diff),
                ):
                    result[n + "_proj"] = projection(z, real)
                    result[n + "_gain"] = gain(z, real)
                result["sigmoid_gain"] = (
                    gain(total, residual + real)
                    if np.linalg.norm(residual + real) > 1e-10
                    else None
                )
                _, alt_y = a.compose_rgb_y(d.quantize(full), col)
                quant = (alt_y.astype(float) - y0) / 255.0
                result["rgb_proj"] = projection(quant, real)
                result["rgb_gain"] = gain(quant, real)
                result["rgb_changed"] = float(np.mean(alt_y != y0))
    for route in ROUTES:
        opt, sar = (stages[j, route] for j in range(2))
        prev = None
        for name, u, v in zip(LAYERS, opt, sar):
            db = float(20 * np.log10(u / v)) if min(u, v) > 1e-12 else None
            key = route + "_" + name
            result[key + "_O"] = float(u)
            result[key + "_S"] = float(v)
            result[key + "_db"] = db
            result[key + "_step_db"] = (
                db - prev if prev is not None and db is not None else None
            )
            prev = db
    for route in ROUTES:
        for group, (left, right) in stage.GROUPS.items():
            right = "conv2" if right == "sigmoid" else right
            before, after = (result[route + "_" + k + "_db"] for k in (left, right))
            result[route + "_" + group + "_change_db"] = (
                after - before if None not in (before, after) else None
            )
    if any(v is not None and not np.isfinite(v) for v in result.values()):
        raise FloatingPointError("Nonfinite perturbation response")
    return result


@torch.inference_mode()
def scene(net, pair, device, archived, prior, folder, arm):
    _, s, col, (o, x) = d.source_pair(pair, device)
    optical = col[:, :, 0]
    _, zones, refs, _ = p.evidence(optical, s)
    codes = [net["encoder"](src)[:2] for src in (o, x)]
    sums = [u + v for u, v in zip(*codes)]
    fused = [net[k + "_fuse"](sums[j]) for j, k in enumerate(ROUTES[:2])]
    normal = stage.trace(net["decoder"], o, fused)
    torch.testing.assert_close(
        normal["sigmoid"], net["decoder"](o, *fused)[0], atol=0, rtol=0
    )
    rgb, y0 = a.compose_rgb_y(d.quantize(normal["sigmoid"]), col)
    if archived is not None:
        if not np.array_equal(rgb, cv2.imread(str(archived))):
            raise ValueError("E16 replay mismatch " + str(archived))
        scores = [float(prior[n]) if prior[n] else None for n in d.METRICS]
    else:
        out = folder / (arm + ".png")
        p.atomic_rgb(out, cv2.imencode(".png", rgb)[1].tobytes())
        scores = [
            float(z) if np.isfinite(z) else None
            for z in p.score_one(out, pair, hashlib.sha256(y0.tobytes()).hexdigest())[0]
        ]
    evidence = dom.measure(optical, s, y0, zones, refs)
    if prior is not None:
        for name in ("O_retained", "S_retained", "S_mae"):
            if prior[name]:
                np.testing.assert_allclose(
                    evidence[name], float(prior[name]), atol=1e-9, rtol=0
                )
    stats = spatial(net, o, codes, fused, normal)
    dx = probe(optical, s, zones["opt_private"])
    trials = []
    if dx is not None:
        for dose in DOSES:
            trials.append(
                dict(
                    dose=dose,
                    **run_probe(
                        net, o, x, codes, sums, fused, normal, dose * dx, col, y0
                    ),
                )
            )
    return dict(
        scores=scores,
        evidence=evidence,
        spatial=stats,
        trials=trials,
        pixels=int(np.count_nonzero(dx)) if dx is not None else 0,
    )


def groups(i, g, records):
    near = all(records[k, i]["evidence"]["S_near"] for k in ARMS)
    return (
        "all",
        dom.band(g),
        "id_low" if int(i) < 12000 else "id_high",
        "both_near" if near else "rest",
    )


def summarize(work, ids, mass, records):
    trials = []
    spatial_rows = []
    scores = {}
    for k in ARMS:
        (work / k).mkdir(exist_ok=True)
        scores[k] = []
        for i in ids:
            row = records[k, i]
            h = dict(
                scene=i,
                arm=k,
                G_s_mass=mass[i],
                band=dom.band(mass[i]),
                probe_pixels=row["pixels"],
            )
            spatial_rows.append({**h, **row["evidence"], **row["spatial"]})
            scores[k].append((row["scores"], [], ()))
            for t in row["trials"]:
                trials.append({**h, **t})
    means = d.summarize(
        work, ids, scores, [ARMS], diagnostic_fields=(), source_metrics=()
    )
    p.write(work / "registry_metrics.json", means)
    a.table(work / "spatial.csv", spatial_rows)
    if not trials:
        raise ValueError("No usable optical-private perturbations")
    a.table(work / "trials.csv", trials)
    summaries = []
    labels = {
        **dom.LABELS,
        "both_near": "两模型均近似 SAR",
        "rest": "其余场景",
        "id_low": "编号<12000",
        "id_high": "编号≥12000",
    }
    focus = (
        "base_mae_dn",
        "detail_mae_dn",
        "joint_mae_dn",
        "skip_mae_dn",
        "O_retained",
        "joint_encoder_db",
        "joint_fusion_change_db",
        "joint_compression_change_db",
        "joint_transformer_change_db",
        "joint_head_change_db",
        "joint_conv2_db",
        "residual_proj",
        "logit_gain",
        "cancellation",
        "O_joint_proj",
        "skip_only_proj",
        "total_proj",
        "total_gain",
        "S_joint_gain",
        "sigmoid_gain",
        "rgb_proj",
    )
    lines = [
        "# E16 光学私有结构路径诊断",
        "",
        "阶段 dB 表示相同扰动在光学与 SAR 两路的响应增益比，负值表示光学较弱。阶段追踪到输出卷积为止，固定光学跳连。完整输出响应另计。见 summary.csv 中两种剂量、各分支、逐层变化与配对区间。",
        "",
    ]
    for label, desc in labels.items():
        selected_ids = [i for i in ids if label in groups(i, mass[i], records)]
        if not selected_ids:
            continue
        lines.extend(
            [
                "## " + desc,
                "",
                "|指标|共同景数|原版|D3|D3−原版|",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for dose in (0.0, *DOSES):
            subset = {
                (r["arm"], r["scene"]): r
                for r in (spatial_rows if dose == 0 else trials)
                if r.get("dose", 0) == dose
            }
            valid = [i for i in selected_ids if all((k, i) in subset for k in ARMS)]
            if not valid:
                continue
            fields = [
                n
                for n in subset[ARMS[0], valid[0]]
                if n not in ("scene", "arm", "G_s_mass", "band", "probe_pixels", "dose")
            ]
            for name in fields:
                x, y = np.array(
                    [[subset[k, i][name] for i in valid] for k in ARMS], float
                )
                stat = dom.paired(x, y)
                summaries.append(
                    dict(
                        group=label,
                        dose=dose,
                        metric=name,
                        eligible=len(selected_ids),
                        **stat,
                    )
                )
                if dose != 0.5 and name in focus and stat["n"]:
                    lines.append(
                        f"|{name}|{stat['n']}|{stat['control']:.6f}|{stat['D3']:.6f}|{stat['delta']:+.6f}|"
                    )
        lines.append("")
    a.table(work / "summary.csv", summaries)
    a.table(
        work / "localization.csv",
        [
            t
            for t in summaries
            if t["metric"].endswith(("_change_db", "_encoder_db"))
            or t["metric"] in focus
        ],
    )
    (work / "report.md").write_text("\n".join(lines) + "\n", encoding="utf8")


def evaluate(out, device, spec, files, models, refs, mass, manifest):
    token = a.digest(spec)
    work = out.with_name("." + out.name + "-pending")
    save_once(work / "plan.json", spec)
    ids = spec["ids"]
    records = {}
    for j, i in enumerate(ids, 1):
        folder = work / "cache" / i
        paths = files[i]
        if not folder.exists():
            if [p.sha(f) for f in paths] != spec["hashes"][i]:
                raise ValueError("Changed input " + i)
            tmp = p.stage_dir(folder)
            rows = {}
            for n, k in enumerate(ARMS):
                archived = paths[2 + n] if spec["split"] == "test" else None
                rows[k] = scene(
                    models[k], paths[:2], device, archived, refs.get((i, k)), tmp, k
                )
            if rows["control"]["pixels"] != rows["D3"]["pixels"]:
                raise ValueError("Different probe masks")
            p.write(tmp / "record.json", dict(token=token, scene=i, rows=rows))
            (tmp / "sha256").write_text(p.sha(tmp / "record.json"), encoding="ascii")
            tmp.rename(folder)
        data = p.read(
            dom.verified(
                folder / "record.json", (folder / "sha256").read_text(encoding="ascii")
            )
        )
        if (data["scene"], data["token"]) != (i, token):
            raise ValueError("Wrong cached scene " + i)
        for k in ARMS:
            records[k, i] = data["rows"][k]
        if j == 1 or j % 10 == 0:
            print(j, len(ids), i, flush=True)
    summarize(work, ids, mass, records)
    split = work / "selected_split_manifest.json"
    p.write(split, selected(manifest, spec["split"], ids))
    artifacts = {
        f.relative_to(work).as_posix(): p.sha(f)
        for f in work.rglob("*")
        if f.is_file() and f.name != "run_metadata.json"
    }
    p.write(
        work / "run_metadata.json",
        dict(
            protocol=token,
            artifacts=artifacts,
            metric_profile="paper",
            output_policy=spec["output_policy"],
            checkpoints=spec["checkpoints"],
            split_manifest_sha256=p.sha(split),
            device=spec["device"],
            scoring_input="saved uint8 RGB then OpenCV YCrCb Y",
            reused=str(dom.TEST) if spec["split"] == "test" else None,
        ),
    )
    work.rename(out)


def register(out, spec):
    token = a.digest(spec)
    metadata = out / "run_metadata.json"
    meta = p.read(metadata)
    if meta["protocol"] != token or p.read(out / "plan.json") != spec:
        raise ValueError("Unexpected protocol")
    for name, h in meta["artifacts"].items():
        dom.verified(out / name, h)
    print("OK", out / "report.md", flush=True)
    if spec["smoke"]:
        return
    group = "QXS-E16-OPTICAL-PATHS-" + token[:12]
    scores = out / "registry_metrics.json"
    entries = []
    for k, values in p.read(scores).items():
        entries.append(
            dict(
                id=group + "-" + k,
                comparable_group=group,
                task="diagnostic",
                status="source_audit_complete",
                dataset="QXS-SAROPT",
                method="E16 optical paths " + k,
                offset=0,
                split=spec["split"],
                sample_count=len(spec["ids"]),
                split_manifest=(out / "selected_split_manifest.json").as_posix(),
                split_manifest_sha256=meta["split_manifest_sha256"],
                result_dir=(out / k).as_posix(),
                raw_metrics=(out / k / "metrics.csv").as_posix(),
                metadata_path=metadata.as_posix(),
                metrics=values,
                metric_profile="paper",
                output_policy=spec["output_policy"],
                **spec["checkpoints"][k],
                metric_source=dict(
                    type="json_paths",
                    path=scores.as_posix(),
                    paths={n: [k, n] for n in values},
                ),
            )
        )
    d.register_many(entries)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("check", "smoke", "all"))
    cli.add_argument("--device", required=True, choices=["cuda"])
    cli.add_argument("--metric-profile", required=True, choices=["paper"])
    cli.add_argument("--cohort", choices=("dev64", "test1000"), default="test1000")
    args = cli.parse_args()
    dom.configure()
    device = d.cuda_device(args.device)
    bundle = protocol(device, args.cohort, args.mode == "smoke")
    spec = bundle[0]
    out = (
        Path("tmp") / ("optical_paths_" + uuid4().hex[:10])
        if spec["smoke"]
        else ROOT / (a.digest(spec)[:12] + "_" + args.cohort)
    )
    print(spec["device"]["name"], len(spec["ids"]), out, flush=True)
    if args.mode == "check":
        return
    if not out.exists():
        evaluate(out, device, *bundle)
    register(out, spec)


if __name__ == "__main__":
    main()
