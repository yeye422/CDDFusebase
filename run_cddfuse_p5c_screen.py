"""Frozen C0/C3 E7 dev-only screen. No optimizer or training entry point."""

import argparse
from pathlib import Path
from unittest.mock import patch
import numpy as np
import run_cddfuse_p5c as r

OUT = Path("test_result/cddfuse_p5c_screen_v1")
C3_SHA = "5abb618db640cf7b57016ad48eb603b5c1e119e7f40a6721e999b7768a43941e"
LOCK = Path("test_result/cddfuse_p5c_v1/174ca054551b/split_plan.json")
# Relative decreases on two cost metrics. Absolute non-inferiority margins elsewhere.
LIMITS = {
    "Nabf": -0.10,
    "sar_private_S_overshoot": -0.10,
    "sar_private_S_projection": 0.01,
    "sar_private_S_alignment": 0.002,
    "Qabf": 0.003,
    "SSIM_O": 0.005,
}
REPORT = r.summarize


def gate(name, control, candidate):
    x = np.array([control, candidate], dtype=float).T
    x = x[np.isfinite(x).all(1)]
    n = len(x)
    limit = LIMITS[name]
    result = dict(metric=name, n=n, threshold=limit)
    if n < 2:
        return dict(**result, status="insufficient")
    u, v = x.T
    if limit < 0 and u.mean() <= 0:
        return dict(**result, status="insufficient")
    margin = (1 + limit) * u - v if limit < 0 else v - u + limit
    draws = np.random.default_rng(42).integers(n, size=(2000, n))
    lo, hi = np.quantile(margin[draws].mean(1), [0.025, 0.975])
    status = "pass" if margin.mean() >= -1e-12 else ("miss" if hi < 0 else "uncertain")
    return dict(
        **result,
        c0=float(u.mean()),
        c3=float(v.mean()),
        delta=float((v - u).mean()),
        relative=float(v.mean() / u.mean() - 1) if limit < 0 else None,
        margin=float(margin.mean()),
        margin_low=float(lo),
        margin_high=float(hi),
        status=status if n >= 48 else "insufficient",
    )


def decide(gates):
    states = {g["status"] for g in gates}
    if "insufficient" in states:
        return "有效景不足，暂缓追加训练"
    if "miss" in states:
        return "至少一项明确未达标，暂停当前 C3 的追加训练"
    if "uncertain" in states:
        return "部分均值未达标且区间跨界，暂缓追加训练"
    if any(g["margin_low"] < 0 for g in gates):
        return "六项均值达标，部分区间跨界，优先用现有权重复核"
    return "六项均值及区间达标，建议先做 C2 静态分解对照"


def summary(work, ids, rows):
    REPORT(work, ids, rows)

    def values(arm, key):
        if key in r.d.METRICS:
            return [rows[arm, i]["scores"][r.d.METRICS.index(key)] for i in ids]
        return [rows[arm, i]["extra"][key] for i in ids]

    gates = [gate(key, values("C0", key), values("C3", key)) for key in LIMITS]
    r.p.write(work / "decision.json", dict(recommendation=decide(gates), gates=gates))
    lines = [
        "# C3 E7 开发集筛查",
        "",
        decide(gates),
        "",
        "|指标|共同景数|C0|C3|变化|达标余量的 95% 区间|判断|",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    labels = dict(
        insufficient="不足",
        miss="未通过",
        uncertain="均值未过，区间跨界",
        **{"pass": "均值通过"},
    )
    for g in gates:
        if "c0" not in g:
            lines.append(f"|{g['metric']}|{g['n']}|—|—|—|—|不足|")
            continue
        change = (
            f"{g['relative']:+.2%}"
            if g["relative"] is not None
            else f"{g['delta']:+.5f}"
        )
        lines.append(
            f"|{g['metric']}|{g['n']}|{g['c0']:.5f}|{g['c3']:.5f}|{change}|[{g['margin_low']:.5f}, {g['margin_high']:.5f}]|{labels[g['status']]}|"
        )
    lines += [
        "",
        "Nabf 和 SAR 私有边过冲要求相对下降至少 10%，余量为 0.9×C0−C3。私有边投影、方向、Qabf、SSIM-O 的最大允许损失依次为 0.01、0.002、0.003、0.005，余量为 C3−C0 加允许损失。余量以原指标单位表示，非负为达标。",
        "每项取共同有限景，至少 48 景。按景配对重采样 2000 次。区间只反映这一批场景，未校正多重比较。进一步核对 paired_comparison.csv 的点线响应、MI-O/S、VIF、SCD、MS-SSIM 和 joint.csv 的逐景取舍。",
        "C0 与 C3 的容量和分解头同时变化。仅凭本表不能归因于条件旋转。",
    ]
    (work / "decision.md").write_text("\n".join(lines) + "\n", encoding="utf8")


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=["check", "dev"])
    cli.add_argument("--device", choices=["cuda"], required=True)
    cli.add_argument("--metric-profile", choices=["paper"], required=True)
    args = cli.parse_args()
    device = r.d.cuda_device(args.device)
    _, _, m, recipe, plan = r.protocol(device)
    root = r.ROOT / plan["training"][:12]
    if plan != r.p.read(LOCK) or recipe != r.p.read(root / "protocol.json"):
        raise ValueError("P5-C training or cohort drift")
    if r.p.sha(r.d.ckpt(root, "C3", 7)) != C3_SHA:
        raise ValueError("Unexpected C3 E7")
    ids = plan["cohorts"]["dev"]
    if (
        len(set(ids)) != 64
        or len(ids) != 64
        or set(ids) & set(plan["cohorts"]["confirm"])
    ):
        raise ValueError("Invalid dev64")
    plan = dict(
        plan, screen=r.p.sha(Path(__file__)), cohorts={"dev": ids}, arms=["C0", "C3"]
    )
    print("Frozen E7 C0 and C3 | dev64 |", device, flush=True)
    if args.mode == "check":
        r.load_c0()
        r.check(root, "C3", 7, plan["training"])
        print("OK", root)
        return
    with patch.multiple(r, ARMS=("C0", "C3"), OUT=OUT, summarize=summary):
        r.evaluate(root, plan, m, "dev", device)
    specs = dict(
        plan=plan,
        cohort="dev",
        ids=ids,
        inputs={i: [r.p.sha(f) for f in r.p.image_pair(m, i)] for i in ids},
        checkpoint_hashes={"C0": plan["c0"], "C3": C3_SHA},
        smoke=False,
    )
    out = OUT / (r.a.digest(specs)[:12] + "_dev")
    print(out / "decision.md")
    print((out / "decision.md").read_text(encoding="utf8"))


if __name__ == "__main__":
    main()
