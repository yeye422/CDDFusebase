"""Frozen paired C0 E5 stage responses. No training or parameter changes."""

import argparse
import csv
import hashlib
from collections import defaultdict
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
import torch

import run_cddfuse_branch_audit as audit
import run_dgbf_d3 as cross
from run_dgbf_mechanism import a, b, c, d, p, guard, base, train, old, save_once
from run_cddfuse_branch_audit import archive

OUT = Path("test_result/cddfuse_stage_audit_v1")
S0_DIR = audit.OUT / "ac0fb21988cf_dev64"
S0_LOCK = "08db6714d1fae07fa17c02d381114538bd05fbaefb474b7c1ea9b5888f10bdd5"
ARMS = ("S0", "D3")
MODES = ("normal", "half", "boost", "shift")
STAGES = (
    "encoder",
    "add",
    "fuse",
    "reduce",
    "block1",
    "block2",
    "block3",
    "block4",
    "conv1",
    "act",
    "conv2",
    "skip",
    "sigmoid",
)
GROUPS = {
    "fusion": ("add", "fuse"),
    "compression": ("fuse", "reduce"),
    "transformer": ("reduce", "block4"),
    "head": ("block4", "sigmoid"),
    "decoder": ("fuse", "sigmoid"),
}
TAGS = ("kind", "seed", "scale", "sign")


def protocol(device, smoke):
    m, prior, s0, sroot, spath = audit.protocol(device, smoke)
    root_plan = archive.verified(cross.REF, cross.LOCK)
    prev = archive.verified(S0_DIR, S0_LOCK)
    dr = Path("models/cddfuse_p6d1d_v1") / root_plan["training"][:12]
    spec = p.read(dr / "protocol.json")
    dp = d.ckpt(dr, "D3", 5)
    ids = prior["ids"]
    if (
        prev["training"] != prior["training"]
        or prev["hashes"]["normal"] != p.sha(spath)
        or root_plan["evaluation"] != prior["evaluation"]
        or root_plan["ids"] != prev["ids"]
        or root_plan["inputs"] != prev["inputs"]
        or any(root_plan["inputs"][i] != prior["inputs"][i] for i in ids)
        or root_plan["checkpoints"]["D0"] != p.sha(spath)
        or root_plan["checkpoints"]["D3"] != p.sha(dp)
        or a.digest(spec) != root_plan["training"]
        or spec["parent"]["parent"] != prior["training"]
        or spec["fixed"] != 0.8662
    ):
        raise ValueError("Unmatched S0/D3 protocol")
    states = {
        "S0": b.load(sroot, "B0", 5, prior["training"]),
        "D3": b.load(dr, "D3", 5, root_plan["training"]),
    }
    for state in states.values():
        c.check_order(state["history"][0], spec["parent"])
    refs = {
        "S0": s0,
        "D3": {
            i: (r, cross.REF / "D3" / "rgb" / (i + ".png"))
            for i, r in cross.d3_archive(ids).items()
        },
    }
    with (S0_DIR / "probes.csv").open(encoding="utf-8-sig") as stream:
        previous = defaultdict(list)
        for t in csv.DictReader(stream):
            if t["scene"] in s0:
                previous[t["scene"]].append(t)
    for i in ids:
        ref = s0[i][0]["trials"]
        if (
            not ref
            or len(previous[i]) != len(ref)
            or len(ref) != len(refs["D3"][i][0]["trials"])
        ):
            raise ValueError("Probe count " + i)
        for r, t, u in zip(ref, previous[i], refs["D3"][i][0]["trials"]):
            if any(str(r[k]) != str(t[k]) or r[k] != u[k] for k in TAGS):
                raise ValueError("Probe tags " + i)
    paths = {
        k + "_" + mode: path for k, path in zip(ARMS, (spath, dp)) for mode in MODES
    }
    plan = dict(
        prior,
        training=dict(S0=prior["training"], D3=root_plan["training"]),
        hashes={k: p.sha(v) for k, v in paths.items()},
        checkpoint={k: v.as_posix() for k, v in paths.items()},
        reused=dict(S0=prior["reused"]["normal"], D3=(cross.REF / "D3").as_posix()),
        archive=dict(S0=S0_LOCK, D3=cross.LOCK),
        code={
            **prior["code"],
            **{
                Path(f).name: p.sha(f)
                for f in (__file__, audit.__file__, cross.__file__)
            },
        },
        stages=list(STAGES),
        step=0.5,
        shift_pixels=8,
    )
    return m, plan, states, refs, previous, paths


def trace(dec, o, feats):
    t = {}
    z = t["reduce"] = dec.reduce_channel(torch.cat(feats, 1))
    for n, block in enumerate(dec.encoder_level2, 1):
        z = t["block" + str(n)] = block(z)
    for key, layer in zip(("conv1", "act", "conv2"), dec.output):
        z = t[key] = layer(z)
    t["skip"] = z + o
    t["sigmoid"] = dec.sigmoid(t["skip"])
    if tuple(t) != STAGES[3:]:
        raise ValueError("Unexpected decoder")
    return t


def changes(dec, o, fused, replaced, ref, j):
    pair = list(fused)
    pair[j] = replaced
    alt = trace(dec, o, pair)
    return {k: alt[k] - ref[k] for k in alt}


def rms(x):
    return x.square().mean().sqrt()


def equalize(deltas):
    lengths = torch.stack([rms(z) for z in deltas])
    if not bool((lengths > 1e-12).all()):
        raise ValueError("Degenerate fused response")
    return [z * (lengths.min() / lengths[j]) for j, z in enumerate(deltas)]


def ratios(bv, dv):
    if not np.isfinite([bv, dv]).all() or np.min([bv, dv]) <= 0:
        raise ValueError("Nonfinite or zero response")
    return 20 * np.log10(np.asarray(dv) / np.asarray(bv))


def signal_probe(
    models, source, original, perturbed, codes, merged, fused, o, ref, roi
):
    # Lock the optical skip to o throughout branch comparisons.
    dec = models["decoder"]
    nxt = models["encoder"](perturbed)[:2]
    sums = [nxt[j] + codes[1 - source][j] for j in range(2)]
    ff = [models[name + "_fuse"](z) for name, z in zip(audit.BRANCHES, sums)]
    deltas = [x - y for x, y in zip(ff, fused)]
    matched = equalize(deltas)
    dx = a.array(perturbed - original)
    natural = []
    equal = []
    outputs = []
    row = {}
    for j, name in enumerate(audit.BRANCHES):
        diff = changes(dec, o, fused, ff[j], ref, j)
        levels = [
            nxt[j] - codes[source][j],
            sums[j] - merged[j],
            deltas[j],
            *diff.values(),
        ]
        natural.append(torch.stack([rms(z) for z in levels]))
        outputs.append(a.array(diff["sigmoid"]))
        del diff, levels
        # Match the two per-branch perturbations after fusion, before channel reduction.
        pair = list(fused)
        pair[j] = fused[j] + matched[j]
        alt = dec(o, *pair)[0] - ref["sigmoid"]
        equal.append(torch.stack([rms(pair[j] - fused[j]), rms(alt)]))
        for key, v in old.effects(a.array(alt), dx, roi).items():
            row["matched_" + name + "_" + key] = v
    values = torch.stack(natural).cpu().double().numpy() / np.sqrt(np.mean(dx**2))
    eq = torch.stack(equal).cpu().double().numpy()
    np.testing.assert_allclose(eq[0, 0], eq[1, 0], rtol=1e-3, atol=1e-10)
    row["matched_decoder_db"] = float(ratios(*(eq[:, 1] / eq[:, 0])))
    # Signed route endpoints use the same symmetric allocation as the prior audit.
    y = a.array(ref["sigmoid"])
    joint = a.array(dec(o, *ff)[0])
    cb, cd, interaction, total, _ = a.effects(y, y + outputs[0], y + outputs[1], joint)
    for key, z in (
        ("base", cb),
        ("detail", cd),
        ("interaction", interaction),
        ("total", total),
    ):
        for n, val in old.effects(z, dx, roi).items():
            row[key + "_" + n] = val
    if source == 0:
        direct = a.array(dec(perturbed, *ff)[0]) - joint
        for n, val in old.effects(direct, dx, roi).items():
            row["direct_" + n] = val
    else:
        for n in ("proj", "gain", "outside"):
            row["direct_" + n] = 0.0
    row.update(stage_metrics(values))
    if not np.isfinite(list(row.values())).all():
        raise ValueError("Nonfinite stage")
    return row


def stage_metrics(values):
    # A falling D/B may reflect a stronger Base, even if Detail never weakens.
    row = {}
    db = ratios(*values)
    for n, k in enumerate(STAGES):
        row[k + "_base"] = float(values[0, n])
        row[k + "_detail"] = float(values[1, n])
        row[k + "_db"] = float(db[n])
        row[k + "_step_db"] = float(db[n] - (db[n - 1] if n else 0))
        for j, branch in enumerate(audit.BRANCHES):
            previous = values[j, n - 1] if n else 1.0
            row[f"{k}_{branch}_step_db"] = float(20 * np.log10(values[j, n] / previous))
    for key, (start, end) in GROUPS.items():
        row[key + "_change_db"] = row[end + "_db"] - row[start + "_db"]
        for branch in audit.BRANCHES:
            row[f"{key}_{branch}_change_db"] = float(
                20 * np.log10(row[end + "_" + branch] / row[start + "_" + branch])
            )
    return row


def interventions(detail):
    centered = detail - detail.mean((-2, -1), keepdim=True)
    return dict(
        half=detail - 0.5 * centered,
        boost=detail + 0.5 * centered,
        shift=detail + 0.5 * centered.roll(8, -1),
    )


@torch.inference_mode()
def scene(models, arm, pair, ref, previous, tmp, device):
    _, s, col, (o, x) = d.source_pair(pair, device)
    codes = [models["encoder"](z)[:2] for z in (o, x)]
    merged = [u + v for u, v in zip(*codes)]
    fused = [models[k + "_fuse"](z) for k, z in zip(audit.BRANCHES, merged)]
    dec = models["decoder"]
    original = trace(dec, o, fused)
    y = original["sigmoid"]
    torch.testing.assert_close(y, dec(o, *fused)[0], rtol=0, atol=1e-6)
    rgb, _ = a.compose_rgb_y(d.quantize(y), col)
    if hashlib.sha256(cv2.imencode(".png", rgb)[1].tobytes()).hexdigest() != ref["rgb"]:
        raise ValueError("Changed normal RGB " + arm)
    info, private = a.layout(col[:, :, 0], s)
    trials = []
    for n, (tag, sp, dx, roi) in enumerate(
        base.b.perturb(x, a.probes(s, info, private))
    ):
        hist = ref["trials"][n]
        if any(tag[k] != hist[k] for k in TAGS):
            raise ValueError("Probe mismatch")
        op = o + (sp - x)
        if bool(((op < 0) | (op > 1)).any()):
            raise ValueError("Clipped probe")
        np.testing.assert_allclose(a.array(op - o), dx, rtol=0, atol=1e-7)
        for j, (src, z, zp) in enumerate((("opt", o, op), ("sar", x, sp))):
            row = signal_probe(models, j, z, zp, codes, merged, fused, o, original, roi)
            if src == "sar":
                for key in ("gain", "proj", "outside"):
                    np.testing.assert_allclose(
                        row["total_" + key], hist[key], rtol=1e-4, atol=1e-6
                    )
            if arm == "S0":
                for branch in audit.BRANCHES:
                    for key in ("gain", "proj"):
                        k = branch + "_" + key
                        np.testing.assert_allclose(
                            row[k],
                            float(previous[n][("opt_" if j == 0 else "") + k]),
                            rtol=1e-4,
                            atol=1e-6,
                        )
            trials.append(dict(source=src, **tag, **row))
    if len(trials) != 2 * len(ref["trials"]):
        raise ValueError("Incomplete scene")
    ctx = (col[:, :, 0], s, base.audit.source_masks(col[:, :, 0], s))
    images = {}
    for mode, new in interventions(fused[1]).items():
        alt = dec(o, fused[0], new)[0]
        guard.check_tensor_list(dict(y=alt), mode)
        record = guard.pilot.score(tmp / (mode + ".png"), alt, col, pair, ctx, device)
        images[mode] = dict(record, mae_dn=float((alt - y).abs().mean() * 255))
    return dict(trials=trials, images=images)


def summarize(work, trials, ids):
    # Key by probe identity, never by the insertion order of archived CSV fields.
    rows = []
    fields = ("source", *TAGS)
    for i in ids:
        left, right = (trials[k, i] for k in ARMS)
        if not left or len(left) != len(right):
            raise ValueError(i)
        for x, y in zip(left, right):
            if any(x[n] != y[n] for n in fields) or x.keys() != y.keys():
                raise ValueError("Unpaired trial " + i)
            metrics = [n for n in x if n not in fields]
            for label, t in (
                ("S0", x),
                ("D3", y),
                ("D3_minus_S0", {n: y[n] - x[n] for n in metrics}),
            ):
                rows.append(
                    dict(
                        scene=i,
                        arm=label,
                        **{n: x[n] for n in fields},
                        **{n: t[n] for n in metrics},
                    )
                )
    a.table(work / "trials.csv", rows)
    audit.aggregate(work, "stages", rows, ("arm", "source", "kind", "scale"), metrics)
    with (work / "stages_summary.csv").open(encoding="utf-8-sig") as f:
        stats = list(csv.DictReader(f))
    # Include all stages in CSV, with a short Chinese readout for the full dose.
    lines = [
        "# C0 E5 分支响应定位",
        "",
        "单位为 dB。编码列是初始 Detail/Base，融合至输出各列是该段的相对变化。等幅解码列是独立对照。负变化表示 Detail 相对减弱，也可能源于 Base 增强。D3_minus_S0 为配对差值。各支绝对变化及区间见 stages_summary.csv。",
        "",
    ]
    for src in ("sar", "opt"):
        lines.extend(
            [
                "## " + src.upper() + " 全剂量",
                "",
                "|监督|扰动|编码|相加|融合|通道压缩|Transformer|输出头|最终 D/B|等幅解码|",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for arm in (*ARMS, "D3_minus_S0"):
            for kind in base.b.PROBES:
                vals = {
                    r["metric"]: float(r["mean"])
                    for r in stats
                    if (r["source"], r["arm"], r["kind"], float(r["scale"]))
                    == (src, arm, kind, 1.0)
                }
                if not vals:
                    continue
                columns = (
                    "encoder_db",
                    "add_step_db",
                    "fusion_change_db",
                    "compression_change_db",
                    "transformer_change_db",
                    "head_change_db",
                    "sigmoid_db",
                    "matched_decoder_db",
                )
                lines.append(
                    f"|{arm}|{kind}|"
                    + "|".join(f"{vals[k]:.3f}" for k in columns)
                    + "|"
                )
        lines.append("")
    (work / "定位摘要.md").write_text("\n".join(lines), encoding="utf8")


def evaluate(m, plan, states, refs, previous, out, device):
    token = a.digest(plan)
    work = out.with_name("." + out.name + "-pending")
    save_once(work / "plan.json", plan)
    records = {}
    trials = {}
    changes = []
    for arm in ARMS:
        models = train.build_models(device, "old_baseline")
        train.load_model_weights(models, states[arm])
        for model in models.values():
            model.eval().requires_grad_(False)
        for j, i in enumerate(plan["ids"], 1):
            ref, rgb = refs[arm][i]
            folder = work / "cache" / arm / i
            if not folder.exists():
                pair = p.image_pair(m, i)
                if [p.sha(z) for z in pair] != plan["inputs"][i]:
                    raise ValueError("Input changed")
                tmp = p.stage_dir(folder)
                item = scene(models, arm, pair, ref, previous[i], tmp, device)
                p.write(
                    tmp / "record.json", dict(token=token, arm=arm, scene=i, **item)
                )
                (tmp / "sha256").write_text(
                    p.sha(tmp / "record.json"), encoding="ascii"
                )
                tmp.rename(folder)
            if p.sha(folder / "record.json") != (folder / "sha256").read_text(
                encoding="ascii"
            ):
                raise ValueError("Cache changed")
            saved = p.read(folder / "record.json")
            if (saved["token"], saved["arm"], saved["scene"]) != (token, arm, i):
                raise ValueError("Wrong cache")
            trials[arm, i] = saved["trials"]
            for mode in MODES:
                name = arm + "_" + mode
                if mode == "normal":
                    row, src = ref, rgb
                else:
                    row = saved["images"][mode]
                    src = folder / (mode + ".png")
                    changes.append(dict(scene=i, arm=name, mae_dn=row["mae_dn"]))
                archive.export_rgb(work, name, i, row, src)
                records[name, i] = row
            print(arm, j, len(plan["ids"]), i, flush=True)
        del models
    summarize(work, trials, plan["ids"])
    a.table(work / "changes.csv", changes)
    pairs = [("S0_normal", "D3_normal")]
    for arm in ARMS:
        pairs.extend((arm + "_normal", arm + "_" + mode) for mode in MODES[1:])
        pairs.append((arm + "_shift", arm + "_boost"))
    archive.summarize(
        work,
        plan["ids"],
        tuple(plan["hashes"]),
        records,
        pairs,
        "C0 E5 融合后 Detail 空间变化干预",
    )
    archive.publish(work, out, m, plan, device)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=["check", "smoke", "evaluate"])
    cli.add_argument("--device", choices=["cuda"], required=True)
    cli.add_argument("--metric-profile", choices=["paper"], required=True)
    args = cli.parse_args()
    guard.configure()
    device = d.cuda_device(args.device)
    smoke = args.mode == "smoke"
    m, plan, states, refs, previous, paths = protocol(device, smoke)
    out = (
        Path("tmp") / ("stage_audit_" + uuid4().hex[:10])
        if smoke
        else OUT / (a.digest(plan)[:12] + "_dev64")
    )
    print(
        "C0 E5, S0 vs D3",
        plan["evaluation"]["training"][:12],
        device,
        len(plan["ids"]),
        out,
        flush=True,
    )
    if args.mode == "check":
        print(
            "Verified checkpoints, training order, archived probes and inputs. No inference."
        )
        return
    if not out.exists():
        evaluate(m, plan, states, refs, previous, out, device)
    archive.register(out, plan, paths, "STAGE-AUDIT")
    print((out / "定位摘要.md").read_text(encoding="utf8"))


if __name__ == "__main__":
    main()
