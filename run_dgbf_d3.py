"""Matched C1/C3 D3 extension. Fresh E4 fork; archive the six E5 cells together."""

import argparse
import csv
from itertools import combinations
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import torch

import cddfuse_p6d1d as loss_d3
import run_dgbf_mechanism as mech
from run_dgbf_mechanism import a, b, c, d, p, old, guard, selected, save_once

ROOT = Path("models/dgbf_d3_v1")
OUT = Path("test_result/dgbf_d3_v1")
REF = Path("test_result/cddfuse_p6d1d_v1/feb844c0ab92_dev")
LOCK = "1c9fc688da3a9d8c5da99db1953ae9b946da6fcf1a2844a54249d58c3d36e023"
S0 = ("C0_S0", "C1_S0", "C3_S0")
D3 = ("C0_D3", "C1_D3", "C3_D3")
ARMS = S0 + D3


def protocol(device):
    recipe, pairs, m, parent, ev, s0_root, s0 = mech.protocol(device)
    prior = mech.verified(REF, LOCK)
    ref_root = Path("models/cddfuse_p6d1d_v1") / prior["training"][:12]
    spec = p.read(ref_root / "protocol.json")
    ref = d.ckpt(ref_root, "D3", 5)
    if (
        prior["evaluation"] != ev
        or prior["inputs"] != s0["inputs"]
        or prior["ids"] != s0["ids"]
        or prior["checkpoints"]["D0"] != parent["reference_sha"]
        or p.sha(ref) != prior["checkpoints"]["D3"]
        or a.digest(spec) != prior["training"]
        or spec["fixed"] != loss_d3.FIXED
        or loss_d3.FIXED != 0.8662
        or spec["parent"]["parent"] != parent["parent"]
        or spec["parent"]["recipe"] != parent["recipe"]
        or any(spec[k] != parent[k] for k in ("train_ids", "init_sha", "fingerprints"))
    ):
        raise ValueError("Unmatched D3 reference")
    for f, h in {**spec["parent"]["code"], **spec["code"]}.items():
        if p.sha(f) != h:
            raise ValueError("D3 code changed: " + f)
    c.check_order(b.load(ref_root, "D3", 5, prior["training"])["history"][0], parent)
    paths = {
        "C0_S0": Path(parent["reference"]),
        "C0_D3": ref,
        **{k + "_S0": d.ckpt(s0_root, k, 5) for k in old.net.ARMS},
    }
    new = dict(
        parent,
        loss="P6-D1-D D3 + 2*decomposition",
        fixed=loss_d3.FIXED,
        selector_training=a.digest(parent),
        d3_training=prior["training"],
        d3_metadata=LOCK,
        s0_metadata=mech.LOCK,
        code={
            **parent["code"],
            **spec["parent"]["code"],
            **spec["code"],
            Path(__file__).name: p.sha(__file__),
            Path(mech.__file__).name: p.sha(mech.__file__),
        },
    )
    return recipe, pairs, m, new, ev, paths, s0, (parent, s0_root)


def components(label, o, s, y, mask, loss):
    # The original DGBF forward calls b.components("B0", ...). Replace just that loss.
    if label != "B0":
        raise ValueError("Unexpected DGBF loss interface")
    return loss_d3.components("D3", o, s, y, mask, loss, generator=None)


def entry(group, arm, *args):
    row = b.entry("QXS-DGBF-D3-" + group, arm, *args)
    row["method"] = "DGBF " + arm + " D3"
    return row


def train_new(root, spec, recipe, pairs, m, device):
    # Single-process scoped bindings keep both archived runners byte-identical.
    with patch.object(b, "components", components), patch.object(old, "entry", entry):
        for k in old.net.ARMS:
            old.fit(root, spec, recipe, pairs, m, device, k)


def audit(root, spec, m):
    if p.read(root / "protocol.json") != spec or p.read(
        root / "train_split.json"
    ) != selected(m, "train", spec["train_ids"]):
        raise ValueError("Training metadata changed")
    for k in old.net.ARMS:
        state = old.load(root, spec, k)
        row = state["history"][0]
        if (
            state["history"] != p.read(root / k / "history_e5.json")
            or "grad_candidate" not in row
            or row["interval_fraction"] <= 0
        ):
            raise ValueError("Incomplete D3 history")
        print("Verified E5", k, "D3", row["interval_alpha"], flush=True)


def d3_archive(ids):
    def table(name):
        with (REF / "D3" / name).open(encoding="utf-8-sig") as stream:
            return {r["image"]: r for r in csv.DictReader(stream) if r["image"] in ids}

    def number(v):
        return float(v) if v and np.isfinite(float(v)) else None

    metrics = table("metrics.csv")
    diag = table("diagnostics.csv")
    out = {}
    for i in ids:
        src = REF / "D3" / "rgb" / (i + ".png")
        out[i] = dict(
            rgb=p.sha(src),
            scores=[number(metrics[i][n]) for n in d.METRICS],
            extra={n: number(v) for n, v in diag[i].items() if n != "image"},
            trials=[],
        )
    with (REF / "trials.csv").open(encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            i = row.pop("scene")
            if i in out and row["arm"] == "D3":
                out[i]["trials"].append(
                    dict(
                        arm="D3",
                        kind=row["kind"],
                        seed=int(row["seed"]),
                        sign=int(row["sign"]),
                        scale=float(row["scale"]),
                        **{n: float(row[n]) for n in ("gain", "proj", "outside")}
                    )
                )
    return out


def differences(values):
    # Same six-arm finite subset and same scene order for each difference of differences.
    for left, right in ((0, 1), (0, 2), (1, 2)):
        s = values[right] - values[left]
        t = values[right + 3] - values[left + 3]
        yield S0[right][:2] + "-" + S0[left][:2], s, t, t - s


def interactions(data, names, ids, ev):
    rows = []
    for j, name in enumerate((*d.METRICS, *names)):
        values = np.asarray(
            [[(*score, *extra)[j] for score, extra, _ in data[k]] for k in ARMS],
            dtype=float,
        )
        for stratum in ("all", "LL", "LH", "HL", "HH"):
            valid = np.isfinite(values).all(0) & np.array(
                [stratum == "all" or ev["strata"][i] == stratum for i in ids]
            )
            n = int(valid.sum())
            if not n:
                continue
            idx = np.random.default_rng(42).integers(n, size=(2000, n))
            for contrast, s, t, delta in differences(values[:, valid]):
                lo, hi = (
                    np.quantile(delta[idx].mean(1), [0.025, 0.975])
                    if n > 1
                    else (None, None)
                )
                rows.append(
                    dict(
                        stratum=stratum,
                        metric=name,
                        contrast=contrast,
                        n=n,
                        s0_delta=s.mean(),
                        d3_delta=t.mean(),
                        interaction=delta.mean(),
                        ci_low=lo,
                        ci_high=hi,
                    )
                )
    return rows


def validate_records(ids, records):
    for i in ids:
        template = records["C0_S0", i]
        for k in ARMS:
            row = records[k, i]
            if row.get("layout", template["layout"]) != template["layout"] or set(
                row["extra"]
            ) != set(template["extra"]):
                raise ValueError("Probe or score mismatch " + k)

            def tags(rec):
                return [
                    (x["kind"], x["seed"], x["scale"], x["sign"]) for x in rec["trials"]
                ]

            if tags(row) != tags(template):
                raise ValueError("Probe order mismatch " + k)


def joint_counts(flags):
    groups = {}
    for row in flags:
        key = row["control"], row["candidate"], row["scale"]
        groups.setdefault(key, []).append(row["grain_down_both_retained"])
    return [
        dict(control=u, candidate=v, scale=scale, n=len(hits),
             retained=sum(hits), fraction=sum(hits) / len(hits))
        for (u, v, scale), hits in groups.items()
    ]


def summary(work, ids, records, ev):
    validate_records(ids, records)
    data, names = mech.summarize(
        work, ids, ARMS, records, list(combinations(ARMS, 2)), "DGBF × D3 E5 dev64"
    )
    a.table(work / "interaction.csv", interactions(data, names, ids, ev))
    for field in ("trials", "locked"):
        rows = [
            dict(scene=i, **dict(t, arm=k))
            for k in ARMS
            for i in ids
            for t in records[k, i].get(field, [])
        ]
        if rows:
            a.table(
                work / ("trials.csv" if field == "trials" else "locked_trials.csv"),
                rows,
            )
    a.table(
        work / "mechanism.csv",
        [
            dict(scene=i, arm=k, **records[k, i]["mechanism"])
            for k in ARMS
            if not k.startswith("C0")
            for i in ids
        ],
    )
    flags = []
    for i in ids:
        for u, v in combinations(ARMS, 2):
            for scale in ("1.0", "0.5"):
                fields = [
                    "grain_gain_" + scale,
                    "point_proj_" + scale,
                    "line_proj_" + scale,
                ]
                x, y = [records[k, i]["extra"] for k in (u, v)]
                if not np.isfinite(np.asarray(
                    [[r[n] for n in fields] for r in (x, y)], dtype=float
                )).all():
                    continue
                g, pt, line = [y[n] - x[n] for n in fields]
                flags.append(
                    dict(
                        scene=i,
                        control=u,
                        candidate=v,
                        scale=scale,
                        grain=g,
                        point=pt,
                        line=line,
                        grain_down_both_retained=int(g < 0 and pt >= 0 and line >= 0),
                    )
                )
    if flags:
        a.table(work / "joint.csv", flags)
        a.table(work / "joint_summary.csv", joint_counts(flags))


def evaluate(root, spec, ev, m, device, refs, prior, smoke=False):
    ids = prior["ids"][:1] if smoke else prior["ids"]
    paths = {**refs, **{k + "_D3": d.ckpt(root, k, 5) for k in old.net.ARMS}}
    hashes = {
        k: p.sha(d.E4 if smoke and k in D3[1:] else path) for k, path in paths.items()
    }
    plan = dict(
        training=a.digest(spec),
        evaluation=ev,
        hashes=hashes,
        smoke=smoke,
        epoch=4 if smoke else 5,
        inputs={i: prior["inputs"][i] for i in ids},
        ids=ids,
        reused={k: v.as_posix() for k, v in refs.items()},
    )
    token = a.digest(plan)
    out = (
        Path("tmp") / ("dgbf_d3_smoke_" + uuid4().hex[:10])
        if smoke
        else OUT / (token[:12] + "_e5_dev")
    )
    print("DGBF D3", out, flush=True)
    if not out.exists():
        work = out.with_name("." + out.name + "-pending")
        save_once(work / "plan.json", plan)
        cached = d3_archive(ids)
        records = {}
        for k in ARMS:
            models = None
            arm = k[:2]
            for j, i in enumerate(ids, 1):
                if k in S0:
                    row, src = mech.archived(arm, i, prior)
                elif k == "C0_D3":
                    row, src = cached[i], REF / "D3" / "rgb" / (i + ".png")
                else:
                    folder = work / "cache" / k / i
                    if not folder.exists():
                        if models is None:
                            models = old.inference_models(
                                root, spec, arm, device, smoke
                            )
                        pair = p.image_pair(m, i)
                        if [p.sha(x) for x in pair] != plan["inputs"][i]:
                            raise ValueError("Input changed")
                        tmp = p.stage_dir(folder)
                        rec = old.measure(
                            models, arm, pair, tmp / "rgb.png", device, smoke
                        )
                        p.write(
                            tmp / "record.json",
                            dict(token=token, arm=k, scene=i, data=rec),
                        )
                        tmp.rename(folder)
                    saved = p.read(folder / "record.json")
                    if (saved["token"], saved["arm"], saved["scene"]) != (token, k, i):
                        raise ValueError("Cache mismatch")
                    row, src = saved["data"], folder / "rgb.png"
                mech.export_rgb(work, k, i, row, src)
                records[k, i] = row
                if j == 1 or j % 8 == 0:
                    print(k, j, i, "archived" if k in refs else "", flush=True)
            del models
        if smoke:
            # Never compare E4 smoke predictions with the archived E5 values.
            validate_records(ids, records)
            if records["C1_D3", ids[0]]["rgb"] != records["C3_D3", ids[0]]["rgb"]:
                raise ValueError("Initial RGB mismatch")
            mech.summarize(
                work, ids, D3[1:], records, [D3[1:]], "DGBF D3 E4 单景接口检查"
            )
        else:
            summary(work, ids, records, ev)
        mech.publish(work, out, m, plan, device)
    mech.register(out, plan, paths, "DGBF-D3")


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument(
        "mode", choices=["all", "check", "smoke", "train", "audit", "evaluate"]
    )
    cli.add_argument("--device", choices=["cuda"], required=True)
    cli.add_argument("--metric-profile", choices=["paper"], required=True)
    flags = cli.parse_args()
    guard.configure()
    device = d.cuda_device(flags.device)
    args, pairs, m, spec, ev, refs, prior, (parent, s0_root) = protocol(device)
    root = ROOT / a.digest(spec)[:12]
    print(
        root,
        spec["device"]["name"],
        "E4 -> E5 FP32 train1024 dev64, C1+D3 C3+D3",
        flush=True,
    )
    if flags.mode == "check":
        for arm in old.net.ARMS:
            models, opts, sched = old.setup(arm, args, device, torch.Generator())
            print(
                "E4",
                arm,
                [(k, len(v.state), sched[k].last_epoch) for k, v in opts.items()],
            )
            del models, opts, sched
        return
    if flags.mode == "smoke":
        return evaluate(root, spec, ev, m, device, refs, prior, True)
    if flags.mode == "all":
        mech.evaluate(m, parent, s0_root, prior, device)
    if flags.mode in ("all", "train"):
        train_new(root, spec, args, pairs, m, device)
    audit(root, spec, m)
    if flags.mode in ("all", "evaluate"):
        evaluate(root, spec, ev, m, device, refs, prior)


if __name__ == "__main__":
    main()
