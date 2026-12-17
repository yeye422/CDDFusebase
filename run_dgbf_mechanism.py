"""Score interventions on the original C3 E5 checkpoint without training."""

import argparse
import hashlib
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
import torch
import run_cddfuse_dgbf as old
from run_cddfuse_dgbf import a, b, c, d, p, guard, base, train, selected, save_once

ARCHIVE = old.OUT / "237be90bfac2_e5_dev"
LOCK = "3e68a99e253f78f041acebda8e12306e5a38373e8da6be8f7a0ccd7fdd7b2a1a"
OUT = Path("test_result/dgbf_mechanism_v1")
MODES = ("normal", "off", "mean", "shift", "swap")


def verified(folder, lock):
    metadata = folder / "run_metadata.json"
    if p.sha(metadata) != lock:
        raise ValueError(f"Metadata changed: {folder}")
    meta = p.read(metadata)
    plan = p.read(folder / "plan.json")
    if (
        a.digest(plan) != meta["protocol"]
        or plan["smoke"]
        or meta["epoch"] != 5
        or meta["metric_profile"] != "paper"
        or meta["output_policy"] != "saved_rgb_uint8_then_y"
    ):
        raise ValueError("Unexpected evaluation protocol")
    for name, h in meta["artifacts"].items():
        if p.sha(folder / name) != h:
            raise ValueError("Changed artifact: " + name)
    return plan


def protocol(device):
    args, pairs, m, spec, ev = old.protocol(device)
    plan = verified(ARCHIVE, LOCK)
    root = old.ROOT / a.digest(spec)[:12]
    if (
        plan["training"] != a.digest(spec)
        or p.read(root / "protocol.json") != spec
        or plan["evaluation"] != ev
        or plan["ids"] != ev["cohorts"]["dev"]
        or plan["inputs"] != p.read(c.OLD / "plan.json")["inputs"]
        or plan["checkpoint_hashes"]["C0"] != spec["reference_sha"]
    ):
        raise ValueError("S0 reference mismatch")
    for arm in old.net.ARMS:
        if p.sha(d.ckpt(root, arm, 5)) != plan["checkpoint_hashes"][arm]:
            raise ValueError("Changed " + arm)
        old.load(root, spec, arm)
    return args, pairs, m, spec, ev, root, plan


def archived(arm, i, plan):
    if arm == "C0":
        row, src = c.archived(
            arm,
            i,
            plan["inputs"][i],
            p.read(c.OLD / "run_metadata.json"),
            p.read(c.OLD / "plan.json"),
        )
    else:
        row = p.read(ARCHIVE / arm / "cache" / i / "record.json")
        src = ARCHIVE / arm / "rgb" / (i + ".png")
        if (row["token"], row["arm"], row["scene"]) != (a.digest(plan), arm, i):
            raise ValueError("S0 archive mismatch")
    if p.sha(src) != row["rgb"]:
        raise ValueError("Changed RGB")
    return row, src


def export_rgb(work, k, i, row, src):
    dst = work / k / "rgb" / (i + ".png")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        p.atomic_rgb(dst, src.read_bytes())
    if p.sha(dst) != row["rgb"]:
        raise ValueError(f"RGB mismatch {k}/{i}")


def interventions(sel, bo, do, bs, ds):
    merged, w = sel(bo, do, bs, ds)
    yield "normal", merged
    yield "off", bo + bs
    yield "mean", sel.combine(bo, bs, w.mean((-2, -1), keepdim=True))
    yield "shift", sel(bo, do.roll(8, -1), bs, ds.roll(8, -1))[0]
    yield "swap", sel(bo, ds, bs, do)[0]


@torch.inference_mode()
def scene(models, pair, ref, folder, device):
    _, s, col, (o, x) = d.source_pair(pair, device)
    bo, do, bs, ds = train.encode_source_pair(models["encoder"], o, x)
    source = (col[:, :, 0], s, base.audit.source_masks(col[:, :, 0], s))
    result = {}
    for mode, merged in interventions(models["selector"], bo, do, bs, ds):
        y = old.decode(models, o, merged, do, ds)
        guard.check_tensor_list(dict(y=y), "intervention")
        if mode == "normal":
            normal = y
            bgr, _ = a.compose_rgb_y(d.quantize(y), col)
            if (
                hashlib.sha256(cv2.imencode(".png", bgr)[1].tobytes()).hexdigest()
                != ref["rgb"]
            ):
                raise ValueError("C3 normal replay differs from archived RGB")
            continue
        mae = float((normal - y).abs().mean() * 255)
        if not np.isclose(mae, ref["mechanism"][mode + "_mae"], rtol=1e-4, atol=1e-5):
            raise ValueError(f"Intervention mismatch {mode}")
        path = folder / (mode + ".png")
        row = guard.pilot.score(path, y, col, pair, source, device)
        result[mode] = dict(row, mae=mae)
    return result


def summarize(work, ids, arms, records, pairs, title):
    names = tuple(records[arms[-1], ids[0]]["extra"])
    data = {}
    for k in arms:
        data[k] = []
        for i in ids:
            r = records[k, i]
            if len(r["scores"]) != len(d.METRICS):
                raise ValueError("Score schema mismatch")
            data[k].append((r["scores"], [r["extra"][n] for n in names], ()))
    scores = d.summarize(
        work, ids, data, pairs, diagnostic_fields=(), source_metrics=names
    )
    p.write(work / "registry_metrics.json", scores)
    values = np.asarray(
        [[r[0] for r in data[k]] for k in arms], dtype=float
    )
    common = np.isfinite(values).all(axis=0)
    lines = [
        "# " + title,
        "",
        "各指标仅统计所有组均有有限值的场景。Nabf 越低越好。",
        "",
        "|指标|共同景数|" + "|".join(arms) + "|",
        "|" + "---|" * (2 + len(arms)),
    ]
    for j, n in enumerate(d.METRICS):
        count = int(common[:, j].sum())
        lines.append(
            f"|{n}|{count}|"
            + "|".join(
                f"{scores[k][n]:.5f}" if count else "—" for k in arms
            )
            + "|"
        )
    (work / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    return data, names


def publish(work, out, m, plan, device):
    manifest = work / "selected_split_manifest.json"
    p.write(manifest, selected(m, "val", plan["ids"]))
    artifacts = {
        f.relative_to(work).as_posix(): p.sha(f)
        for f in work.rglob("*")
        if f.is_file() and f.name != "run_metadata.json"
    }
    p.write(
        work / "run_metadata.json",
        dict(
            protocol=a.digest(plan),
            epoch=plan["epoch"],
            cohort="dev",
            smoke=plan["smoke"],
            checkpoint_hashes=plan["hashes"],
            device=d.device_identity(device),
            metric_profile="paper",
            output_policy="saved_rgb_uint8_then_y",
            manifest_sha256=p.sha(manifest),
            artifacts=artifacts,
            reused=plan["reused"],
            training=plan["training"],
        ),
    )
    work.rename(out)


def register(out, plan, paths, label):
    token = a.digest(plan)
    metadata = out / "run_metadata.json"
    meta = p.read(metadata)
    if (
        meta["protocol"] != token
        or p.read(out / "plan.json") != plan
        or any(p.sha(out / name) != h for name, h in meta["artifacts"].items())
    ):
        raise ValueError("Evaluation changed")
    print((out / "comparison.md").read_text(encoding="utf8"), flush=True)
    if plan["smoke"]:
        return
    scores = out / "registry_metrics.json"
    entries = []
    for k, values in p.read(scores).items():
        item = b.entry(
            "QXS-" + label + "-" + token[:12] + "-E5-DEV",
            k,
            "val",
            paths[k],
            out / "selected_split_manifest.json",
            out / k,
            metadata,
            out / k / "metrics.csv",
            len(plan["ids"]),
        )
        if item["checkpoint_sha256"] != plan["hashes"][k]:
            raise ValueError("Changed checkpoint")
        item.update(
            method=label + " " + k,
            metrics=values,
            metric_profile="paper",
            output_policy=meta["output_policy"],
            metric_source=dict(
                type="json_paths",
                path=scores.as_posix(),
                paths={n: [k, n] for n in values},
            ),
        )
        entries.append(item)
    d.register_many(entries)


def evaluate(m, spec, root, prior, device, smoke=False):
    ids = prior["ids"][:1] if smoke else prior["ids"]
    paths = {k: d.ckpt(root, "C3", 5) for k in MODES}
    plan = dict(
        training=a.digest(spec),
        ids=ids,
        smoke=smoke,
        epoch=5,
        reused={"normal": ARCHIVE.as_posix()},
        hashes={k: prior["checkpoint_hashes"]["C3"] for k in MODES},
        inputs={i: prior["inputs"][i] for i in ids},
        runner=p.sha(__file__),
        archive=LOCK,
        shift_pixels=8,
    )
    token = a.digest(plan)
    out = (
        Path("tmp") / ("dgbf_mech_" + uuid4().hex[:10])
        if smoke
        else OUT / (token[:12] + "_dev64")
    )
    print("C3 interventions", out, flush=True)
    if not out.exists():
        work = out.with_name("." + out.name + "-pending")
        save_once(work / "plan.json", plan)
        models = None
        records = {}
        changes = []
        for j, i in enumerate(ids, 1):
            ref, src = archived("C3", i, prior)
            export_rgb(work, "normal", i, ref, src)
            records["normal", i] = ref
            folder = work / "cache" / i
            if not folder.exists():
                if models is None:
                    models = old.inference_models(root, spec, "C3", device, False)
                pair = p.image_pair(m, i)
                if [p.sha(x) for x in pair] != plan["inputs"][i]:
                    raise ValueError("Source changed")
                tmp = p.stage_dir(folder)
                rows = scene(models, pair, ref, tmp, device)
                p.write(tmp / "record.json", dict(token=token, scene=i, rows=rows))
                tmp.rename(folder)
            saved = p.read(folder / "record.json")
            if (saved["token"], saved["scene"]) != (token, i):
                raise ValueError("Cache mismatch")
            for k in MODES[1:]:
                row = saved["rows"][k]
                export_rgb(work, k, i, row, folder / (k + ".png"))
                records[k, i] = row
                changes.append(
                    dict(
                        scene=i,
                        mode=k,
                        mae_dn=row["mae"],
                        same_rgb=int(row["rgb"] == ref["rgb"]),
                    )
                )
            print("C3", j, i, flush=True)
        a.table(work / "changes.csv", changes)
        summarize(
            work,
            ids,
            MODES,
            records,
            [("normal", k) for k in MODES[1:]],
            "C3 E5 单景检查" if smoke else "C3 E5 引导干预",
        )
        publish(work, out, m, plan, device)
    register(out, plan, paths, "DGBF-C3-MECH")
    return out


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=["check", "smoke", "evaluate", "all"])
    cli.add_argument("--device", choices=["cuda"], required=True)
    cli.add_argument("--metric-profile", choices=["paper"], required=True)
    args = cli.parse_args()
    guard.configure()
    device = d.cuda_device(args.device)
    _, _, m, spec, _, root, prior = protocol(device)
    print("Verified C3 E5", root, spec["device"]["name"])
    if args.mode != "check":
        evaluate(m, spec, root, prior, device, args.mode == "smoke")


if __name__ == "__main__":
    main()
