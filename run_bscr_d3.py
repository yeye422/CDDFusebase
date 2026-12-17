"""One matched R3+D3 E5 fork, frozen head interventions, and paired S0/D3 contrasts."""

import argparse
import csv
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import torch

import run_cddfuse_bscr as pilot
import run_cddfuse_bscr_heads as heads
import run_cddfuse_p6d1d as spatial
import run_dgbf_d3 as cross
from run_cddfuse_bscr import a, b, d, p, guard, save_once, selected, stage
from run_cddfuse_bscr_heads import archive

ROOT = Path("models/bscr_d3_v1")
OUT = Path("test_result/bscr_d3_v1")
S0 = heads.OUT / "1dc191ca3332_dev64"
LOCK = "202323fea30913575b47055f8e2f0e46b60f8d38f56005b64c95f7f77513f5f7"
MODES = ("C0", *heads.ARMS)
ARMS = tuple(f"{k}_{s}" for s in ("S0", "D3") for k in MODES)


def protocol(device, smoke):
    recipe, pairs, m, parent, ev = pilot.protocol(device)
    s0 = archive.verified(S0, LOCK)
    prior = archive.verified(heads.SOURCE, heads.LOCK)
    ref = archive.verified(cross.REF, cross.LOCK)
    orig = spatial.ROOT / ref["training"][:12]
    ds = p.read(orig / "protocol.json")
    dp = d.ckpt(orig, "D3", 5)
    sp = Path(s0["checkpoint"])
    ids = prior["ids"]
    if (
        s0["training"] != prior["training"]
        or a.digest(parent) != prior["training"]
        or s0["ids"] != ids
        or ref["ids"] != ids
        or ref["evaluation"] != ev
        or ref["inputs"] != prior["inputs"]
        or s0["inputs"] != prior["inputs"]
        or p.sha(sp) != prior["checkpoint_hashes"]["R3"]
        or s0["hashes"]["ABD"] != p.sha(sp)
        or p.sha(dp) != ref["checkpoints"]["D3"]
        or ref["checkpoints"]["D0"] != parent["reference_sha"]
        or a.digest(ds) != ref["training"]
        or ds["fixed"] != spatial.spatial.FIXED
        or ds["fixed"] != 0.8662
        or any(ds[k] != parent[k] for k in ("train_ids", "init_sha", "fingerprints"))
    ):
        raise ValueError("C0/R3 E5 protocol mismatch")
    for f, h in {**ds["code"], **ds["parent"]["code"]}.items():
        if p.sha(f) != h:
            raise ValueError("D3 dependency changed " + f)
    spec = dict(
        parent,
        arms=["R3"],
        loss="D3 + 2*decomposition",
        fixed=ds["fixed"],
        s0_training=prior["training"],
        d3_training=ref["training"],
        archive_locks=[heads.LOCK, LOCK, cross.LOCK],
        code={
            **parent["code"],
            **ds["code"],
            **{
                Path(f).name: p.sha(f)
                for f in (__file__, heads.__file__, archive.__file__, cross.__file__)
            },
        },
    )
    root = ROOT / a.digest(spec)[:12]
    paths = {"C0_S0": Path(parent["reference"]), "C0_D3": dp}
    for k in heads.ARMS:
        paths[k + "_S0"] = sp
        paths[k + "_D3"] = sp if smoke else d.ckpt(root, "R3", 5)
    return recipe, pairs, m, spec, root, paths, prior, ref


def forward(models, arm, *args):
    if arm != "R3":
        raise ValueError(arm)
    return spatial.forward(models, "D3", *args, generator=None)


def entry(group, arm, *args):
    item = b.entry("QXS-BSCR-D3-" + group, arm, *args)
    item["method"] = "BSCR R3 + D3"
    return item


def fit(root, spec, recipe, pairs, m, device):
    # Keep pilot setup, optimizer ordering, clipping and fingerprint checks intact.
    with patch.object(b, "forward", forward), patch.object(pilot, "entry", entry):
        pilot.fit(root, spec, recipe, pairs, m, device, "R3")


def audit(root, spec, m):
    if p.read(root / "protocol.json") != spec or p.read(
        root / "train_split.json"
    ) != selected(m, "train", spec["train_ids"]):
        raise ValueError("Training metadata mismatch")
    state = pilot.load(root, spec, "R3")
    if (
        state["history"] != p.read(root / "R3" / "history_e5.json")
        or "interval_alpha" not in state["history"][0]
    ):
        raise ValueError("D3 history mismatch")
    print("Verified R3+D3 E5", root, flush=True)


def references(ids):
    # The staged audit contains matched responses for both original decoders.
    trials = defaultdict(list)
    with (pilot.STAGE / "trials.csv").open(encoding="utf-8-sig") as f:
        for t in csv.DictReader(f):
            if t["arm"] in ("S0", "D3") and t["source"] == "sar" and t["scene"] in ids:
                row = {k: t[k] for k in stage.TAGS}
                row.update(
                    {
                        r + "_" + n: float(t[r + "_" + n])
                        for r in pilot.ROUTES
                        for n in pilot.FIELDS
                    }
                )
                trials[t["arm"], t["scene"]].append(row)
    refs = {}
    d3 = cross.d3_archive(ids)
    for i in ids:
        s0 = p.read(pilot.c.OLD / "B0" / (i + ".json"))
        for s, row in (("S0", s0), ("D3", d3[i])):
            if pilot.tags(row["trials"]) != pilot.tags(trials[s, i]):
                raise ValueError("Changed C0 trial pairing")
            src = pilot.c.OLD / "B0" if s == "S0" else cross.REF / "D3"
            refs["C0_" + s, i] = (
                dict(row, trials=trials[s, i]),
                src / "rgb" / (i + ".png"),
            )
        cache = p.read(S0 / "cache" / i / "record.json")["rows"]
        cache["ABD"] = p.read(heads.SOURCE / "R3" / "cache" / i / "record.json")
        for k in heads.ARMS:
            refs[k + "_S0", i] = (cache[k], S0 / k / "rgb" / (i + ".png"))
    return refs


def deltas(values):
    # Rows ordered C0, A0, AB, AD, ABD, first S0 then D3.
    s0, d3 = np.split(values, 2)
    for j, k in enumerate(heads.ARMS, 1):
        yield "interaction", k, (d3[j] - d3[0]) - (s0[j] - s0[0])
    for label, arr in (("S0", s0), ("D3", d3)):
        for name, z in heads.effects(arr[1:]).items():
            yield label, name, z


def summarize(work, ids, records, smoke):
    trials = []
    diags = {}
    for i in ids:
        ref = records["ABD_S0", i]
        for k in ARMS:
            row = records[k, i]
            if (
                pilot.tags(row["trials"]) != pilot.tags(ref["trials"])
                or not row["trials"]
                or row.get("layout", ref["layout"]) != ref["layout"]
            ):
                raise ValueError("Unpaired probes " + i + " " + k)
            diags[k, i] = pilot.diagnostics(row)
            for t in row["trials"]:
                trials.append(dict(scene=i, arm=k, **{n: t[n] for n in sorted(t)}))
    a.table(work / "sar_trials.csv", trials)
    keys = sorted(set().union(*diags.values()))
    prepared = {
        key: dict(scores=row["scores"], extra={n: diags[key].get(n) for n in keys})
        for key, row in records.items()
    }
    pairs = [
        (u + "_" + s, v + "_" + s)
        for s in ("S0", "D3")
        for u, v in combinations(MODES, 2)
    ]
    pairs.extend((k + "_S0", k + "_D3") for k in MODES)
    title = (
        "单景接口自检，D3 干预列使用 R3+S0 权重，不作结论"
        if smoke
        else "R3 × D3 E5 配对比较与冻结归因"
    )
    data, names = archive.summarize(work, ids, ARMS, prepared, pairs, title)
    matrix = np.asarray([[(*v[0], *v[1]) for v in data[k]] for k in ARMS], float)
    effects = []
    interactions = []
    for j, name in enumerate((*d.METRICS, *names)):
        raw = matrix[:, :, j]
        values = raw[:, np.isfinite(raw).all(0)]
        n = values.shape[1]
        idx = np.random.default_rng(42).integers(n, size=(10000, n)) if n > 1 else None
        for group, key, z in deltas(values):
            lo, hi = (
                np.quantile(z[idx].mean(1), [0.025, 0.975]) if n > 1 else (None, None)
            )
            target = interactions if group == "interaction" else effects
            target.append(
                dict(
                    metric=name,
                    group=group,
                    contrast=key,
                    n=n,
                    delta=z.mean() if n else None,
                    ci_low=lo,
                    ci_high=hi,
                    increases=int((z > 0).sum()),
                )
            )
    a.table(work / "head_effects.csv", effects)
    a.table(work / "interaction.csv", interactions)
    a.table(
        work / "changes.csv",
        [
            dict(scene=i, arm=k + "_" + s, mae_dn=records[k + "_" + s, i]["mae_dn"])
            for s in ("S0", "D3")
            for i in ids
            for k in heads.NEW
        ],
    )


def evaluate(m, root, spec, paths, prior, ref, device, smoke):
    ids = prior["ids"][:1] if smoke else prior["ids"]
    refs = references(ids)
    if smoke:
        root = pilot.ROOT / prior["training"][:12]
        spec = p.read(root / "protocol.json")
    hashes = {k: p.sha(v) for k, v in paths.items()}
    plan = dict(
        ids=ids,
        training=a.digest(spec),
        epoch=5,
        smoke=smoke,
        hashes=hashes,
        checkpoint={k: v.as_posix() for k, v in paths.items()},
        inputs={i: prior["inputs"][i] for i in ids},
        device=d.device_identity(device),
        reused=dict(
            C0_S0=pilot.c.OLD.as_posix(),
            C0_D3=cross.REF.as_posix(),
            R3_S0=S0.as_posix(),
            trials=pilot.STAGE.as_posix(),
        ),
        code=p.sha(__file__),
    )
    token = a.digest(plan)
    out = (
        Path("tmp") / ("bscr_d3_" + uuid4().hex[:10])
        if smoke
        else OUT / (token[:12] + "_dev64")
    )
    print(out, flush=True)
    if not out.exists():
        work = out.with_name("." + out.name + "-pending")
        save_once(work / "plan.json", plan)
        records = {}
        models = pilot.inference_models(root, spec, "R3", device, False)
        for j, i in enumerate(ids, 1):
            folder = work / "cache" / i
            if not folder.exists():
                pair = p.image_pair(m, i)
                if [p.sha(f) for f in pair] != plan["inputs"][i]:
                    raise ValueError("Changed source " + i)
                tmp = p.stage_dir(folder)
                full = pilot.measure(models, "R3", pair, tmp / "ABD.png", device, False)
                rows = heads.scene(models, pair, tmp, full, device)
                rows["ABD"] = full
                p.write(tmp / "record.json", dict(token=token, scene=i, rows=rows))
                (tmp / "sha256").write_text(
                    p.sha(tmp / "record.json"), encoding="ascii"
                )
                tmp.rename(folder)
            if p.sha(folder / "record.json") != (folder / "sha256").read_text(
                encoding="ascii"
            ):
                raise ValueError("Cache changed")
            saved = p.read(folder / "record.json")
            if (saved["token"], saved["scene"]) != (token, i):
                raise ValueError("Cache mismatch")
            for k in ARMS:
                if (k, i) in refs:
                    row, src = refs[k, i]
                else:
                    label = k.split("_")[0]
                    row = saved["rows"][label]
                    src = folder / (label + ".png")
                    if smoke and row["rgb"] != refs[label + "_S0", i][0]["rgb"]:
                        raise ValueError("Single-scene replay differs from R3+S0")
                archive.export_rgb(work, k, i, row, src)
                records[k, i] = row
            print(j, len(ids), i, flush=True)
        summarize(work, ids, records, smoke)
        archive.publish(work, out, m, plan, device)
    archive.register(out, plan, paths, "BSCR-D3")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "mode", choices=["check", "smoke", "train", "audit", "evaluate", "all"]
    )
    cli.add_argument("--device", choices=["cuda"], required=True)
    cli.add_argument("--metric-profile", choices=["paper"], required=True)
    args = cli.parse_args()
    guard.configure()
    device = d.cuda_device(args.device)
    smoke = args.mode == "smoke"
    recipe, pairs, m, spec, root, paths, prior, ref = protocol(device, smoke)
    print("R3+D3 E4->E5", spec["device"]["name"], root, flush=True)
    if args.mode == "check":
        references(prior["ids"])
        pilot.setup("R3", recipe, device, torch.Generator())
        print("Verified E4, R3 setup, S0 and D3 references")
        return
    if args.mode in ("train", "all"):
        fit(root, spec, recipe, pairs, m, device)
    if not smoke:
        audit(root, spec, m)
    if args.mode in ("smoke", "evaluate", "all"):
        evaluate(m, root, spec, paths, prior, ref, device, smoke)


if __name__ == "__main__":
    main()
