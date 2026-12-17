"""Frozen R3 E5 factorial readout ablation on the original BSCR dev cohort."""

import argparse
import hashlib
from itertools import combinations
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
import torch

import run_cddfuse_bscr as pilot
import run_dgbf_mechanism as archive
from run_cddfuse_bscr import a, base, d, guard, old, p, save_once, selected, stage

SOURCE = pilot.OUT / "9bd6fe99efdb_e5_dev"
LOCK = "aeffe194837bd1b640d649eea8299191bcae3ce2a41e1d4495af98c08b02c084"
OUT = Path("test_result/cddfuse_bscr_heads_v1")
NEW = ("A0", "AB", "AD")
ARMS = (*NEW, "ABD")


def protocol(device, smoke):
    prior = archive.verified(SOURCE, LOCK)
    token = a.digest(prior)
    root = pilot.ROOT / prior["training"][:12]
    spec = p.read(root / "protocol.json")
    path = d.ckpt(root, "R3", 5)
    sha = p.sha(path)
    ids = prior["ids"]
    m = p.read(p.MANIFEST)
    if (
        a.digest(spec) != prior["training"]
        or sha != prior["checkpoint_hashes"]["R3"]
        or len(set(ids)) != 64
        or len(ids) != 64
        or ids != prior["evaluation"]["cohorts"]["dev"]
        or p.sha(p.MANIFEST) != p.SPLIT_SHA
        or selected(m, "val", ids) != p.read(SOURCE / "selected_split_manifest.json")
    ):
        raise ValueError("R3 E5 checkpoint or split drift")
    for f, h in {**spec["code"], **prior["evaluation"]["code"]}.items():
        if p.sha(f) != h:
            raise ValueError("Changed pilot dependency " + f)
    if smoke:
        ids = ids[:1]
    refs = {}
    for i in ids:
        row = p.read(SOURCE / "R3" / "cache" / i / "record.json")
        rgb = SOURCE / "R3" / "rgb" / (i + ".png")
        if (
            (row["token"], row["arm"], row["scene"]) != (token, "R3", i)
            or p.sha(rgb) != row["rgb"]
            or len(row["scores"]) != 14
            or not row["trials"]
            or [p.sha(f) for f in p.image_pair(m, i)] != prior["inputs"][i]
        ):
            raise ValueError("Invalid R3 reference " + i)
        refs[i] = (row, rgb)
    plan = dict(
        training=prior["training"],
        epoch=5,
        smoke=smoke,
        ids=ids,
        hashes=dict.fromkeys(ARMS, sha),
        checkpoint=path.as_posix(),
        reused={"ABD": (SOURCE / "R3").as_posix()},
        archive_sha256=LOCK,
        inputs={i: prior["inputs"][i] for i in ids},
        device=d.device_identity(device),
        heads=dict(A0=[], AB=["base"], AD=["detail"], ABD=["base", "detail"]),
        code={
            Path(f).name: p.sha(f)
            for f in (__file__, archive.__file__, guard.pilot.__file__, "net.py")
        },
    )
    models = pilot.inference_models(root, spec, "R3", device, False)
    if any(
        mod.training or any(w.requires_grad for w in mod.parameters())
        for mod in models.values()
    ):
        raise RuntimeError("Frozen inference required")
    return m, plan, models, refs, path


def decode(dec, o, u, v, check=False):
    """Share the expensive joint path. Only remove additive logits before the skip."""
    if dec.arm != "R3":
        raise ValueError(dec.arm)
    joint = dec.original
    z = joint.reduce_channel(torch.cat((u, v), dim=1))
    h = joint.output(joint.encoder_level2(z))
    b, dt = dec.heads[0](u), dec.heads[1](v)
    logits = {"A0": h, "AB": h + b, "AD": h + dt}
    if check:
        logits["ABD"] = h + (b + dt)
    return {k: joint.sigmoid(x + o) for k, x in logits.items()}


@torch.inference_mode()
def scene(models, pair, tmp, ref, device):
    _, s, col, (o, x) = d.source_pair(pair, device)
    enc, dec = models["encoder"], models["decoder"]
    bo, do = enc(o)[:2]

    def fuse(z):
        bs, ds = enc(z)[:2]
        return models["base_fuse"](bo + bs), models["detail_fuse"](do + ds)

    def outputs(u, v):
        return {k: a.array(y) for k, y in decode(dec, o, u, v).items()}

    u, v = fuse(x)
    normal = decode(dec, o, u, v, check=True)
    guard.check_tensor_list(normal, "readouts")
    rgb, _ = a.compose_rgb_y(d.quantize(normal["ABD"]), col)
    if hashlib.sha256(cv2.imencode(".png", rgb)[1].tobytes()).hexdigest() != ref["rgb"]:
        raise ValueError("Full R3 output differs from archive")
    info, private = a.layout(col[:, :, 0], s)
    ctx = (col[:, :, 0], s, base.audit.source_masks(col[:, :, 0], s))
    rows = {}
    for k in NEW:
        row = guard.pilot.score(tmp / (k + ".png"), normal[k], col, pair, ctx, device)
        rows[k] = dict(
            row,
            layout=info,
            trials=[],
            mae_dn=float(255 * (normal[k] - normal["ABD"]).abs().mean()),
        )
    for tag, sp, dx, roi in base.b.perturb(x, a.probes(s, info, private)):
        up, vp = fuse(sp)
        db, dd = stage.equalize([up - u, vp - v])
        left, right, both = outputs(up, v), outputs(u, vp), outputs(up, vp)
        mb, md = outputs(u + db, v), outputs(u, v + dd)
        for k in NEW:
            y = a.array(normal[k])
            cb, cd, _, total, _ = a.effects(y, left[k], right[k], both[k])
            t = dict(tag)
            for route, z in zip(pilot.ROUTES, (cb, cd, total, mb[k] - y, md[k] - y)):
                for name, val in old.effects(z, dx, roi).items():
                    t[route + "_" + name] = val
            rows[k]["trials"].append(t)
    return rows


def effects(values):
    zero, b, d, both = values
    return dict(
        base=((b - zero) + (both - d)) / 2,
        detail=((d - zero) + (both - b)) / 2,
        interaction=both - b - d + zero,
        combined=both - zero,
    )


def summarize(work, ids, records):
    trials = []
    changes = []
    for i in ids:
        ref = records["ABD", i]
        for k in ARMS:
            row = records[k, i]
            if row["layout"] != ref["layout"] or pilot.tags(
                row["trials"]
            ) != pilot.tags(ref["trials"]):
                raise ValueError("Unpaired probes " + i)
            for t in row["trials"]:
                trials.append(dict(scene=i, arm=k, **{n: t[n] for n in sorted(t)}))
            if k != "ABD":
                changes.append(dict(scene=i, arm=k, mae_dn=row["mae_dn"]))
    a.table(work / "sar_trials.csv", trials)
    a.table(work / "changes.csv", changes)
    diag = {key: pilot.diagnostics(row) for key, row in records.items()}
    fields = sorted(set().union(*diag.values()))
    prepared = {
        key: dict(scores=row["scores"], extra={n: diag[key].get(n) for n in fields})
        for key, row in records.items()
    }
    data, names = archive.summarize(
        work, ids, ARMS, prepared, [], "BSCR R3 冻结重建头归因"
    )
    matrix = np.asarray([[(*v[0], *v[1]) for v in data[k]] for k in ARMS], float)
    pairs = []
    heads = []
    for j, name in enumerate((*d.METRICS, *names)):
        raw = matrix[:, :, j]
        values = raw[:, np.isfinite(raw).all(0)]
        n = values.shape[1]
        idx = np.random.default_rng(42).integers(n, size=(10000, n)) if n > 1 else None

        def stats(label, z):
            lo, hi = (
                np.quantile(z[idx].mean(1), [0.025, 0.975]) if n > 1 else (None, None)
            )
            return dict(
                metric=name,
                contrast=label,
                n=n,
                delta=z.mean() if n else None,
                ci_low=lo,
                ci_high=hi,
                increases=int((z > 0).sum()),
            )

        for u, v in combinations(ARMS, 2):
            pairs.append(
                stats(v + "-" + u, values[ARMS.index(v)] - values[ARMS.index(u)])
            )
        for key, z in effects(values).items():
            heads.append(stats(key, z))
    a.table(work / "paired_comparison.csv", pairs)
    a.table(work / "head_effects.csv", heads)
    with (work / "comparison.md").open("a", encoding="utf8") as report:
        print(
            "\nA0 仅保留联合路径，AB 仅开 Base 头，AD 仅开 Detail 头，ABD 复用原 R3。下表为启用重建头后的指标变化，两种开关条件等权。交互为 ABD−AB−AD+A0。\n",
            file=report,
        )
        print(
            "|指标|共同景数|Base|Detail|交互|双头合计|\n|---|---:|---:|---:|---:|---:|",
            file=report,
        )
        for j in range(0, len(heads), 4):
            r = heads[j]
            if r["metric"] in (
                *d.METRICS,
                "point_line_detail_cos_1.0",
                "point_line_detail_outside_fraction_1.0",
                "grain_total_gain_1.0",
                "point_total_proj_1.0",
                "line_total_proj_1.0",
                "sar_private_S_projection",
                "sar_private_S_overshoot",
            ):
                vals = "|".join(
                    f"{x['delta']:.6f}" if x["n"] else "—" for x in heads[j : j + 4]
                )
                print(f"|{r['metric']}|{r['n']}|{vals}|", file=report)


def evaluate(out, m, plan, models, refs, device):
    work = out.with_name("." + out.name + "-pending")
    token = a.digest(plan)
    save_once(work / "plan.json", plan)
    records = {}
    for j, i in enumerate(plan["ids"], 1):
        ref, rgb = refs[i]
        folder = work / "cache" / i
        if not folder.exists():
            tmp = p.stage_dir(folder)
            pair = p.image_pair(m, i)
            if [p.sha(f) for f in pair] != plan["inputs"][i]:
                raise ValueError("Changed input " + i)
            rows = scene(models, pair, tmp, ref, device)
            p.write(tmp / "record.json", dict(token=token, scene=i, rows=rows))
            (tmp / "sha256").write_text(p.sha(tmp / "record.json"), encoding="ascii")
            tmp.rename(folder)
        if p.sha(folder / "record.json") != (folder / "sha256").read_text(
            encoding="ascii"
        ):
            raise ValueError("Cache changed " + i)
        saved = p.read(folder / "record.json")
        if (saved["token"], saved["scene"]) != (token, i):
            raise ValueError("Wrong cache " + i)
        for k in ARMS:
            row, src = (
                (ref, rgb) if k == "ABD" else (saved["rows"][k], folder / (k + ".png"))
            )
            archive.export_rgb(work, k, i, row, src)
            records[k, i] = row
        print(j, len(plan["ids"]), i, flush=True)
    summarize(work, plan["ids"], records)
    archive.publish(work, out, m, plan, device)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=["check", "smoke", "evaluate"])
    cli.add_argument("--device", choices=["cuda"], required=True)
    cli.add_argument("--metric-profile", choices=["paper"], required=True)
    args = cli.parse_args()
    guard.configure()
    device = d.cuda_device(args.device)
    smoke = args.mode == "smoke"
    m, plan, models, refs, path = protocol(device, smoke)
    out = (
        Path("tmp") / ("bscr_heads_" + uuid4().hex[:10])
        if smoke
        else OUT / (a.digest(plan)[:12] + "_dev64")
    )
    print(
        "Frozen R3 E5",
        plan["device"]["name"],
        "reuse ABD, evaluate A0 AB AD",
        len(refs),
        out,
        flush=True,
    )
    if args.mode == "check":
        return
    if not out.exists():
        evaluate(out, m, plan, models, refs, device)
    archive.register(out, plan, dict.fromkeys(ARMS, path), "BSCR-R3-HEADS")


if __name__ == "__main__":
    main()
