"""P3: fixed E16, one-step activation reachability and image-objective conflicts."""

import argparse
import hashlib
import json
from pathlib import Path, WindowsPath
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from uuid import uuid4
import run_cddfuse_local_p2c as prev
from run_cddfuse_conditional_p1 import rows, read, write, sha
import numpy as np
import torch
import torch.nn.functional as F

p, q = prev.p, prev.q
ROOT = Path("test_result/cddfuse_reach_p3_v1")
PARENT = "eb9228290c3284aa0b6c23d70bf7b7c0298b1b29ca02c6c4db5ac79c58e2a6b7"
A = p.BASELINE
# All comparisons use the same E16 image anchor. L0 and L4 cross every site.
SITES = (
    "A1_base_in",
    "A2_detail_in",
    "A12_joint_in",
    "A3_fused",
    "A4_reduced",
    "A5_logit",
    "A6_image",
)
OBJECTIVES = ("L0", "L1", "L2", "L3", "L4", "L5", "I", "G")
ARMS = [
    (l, s) for l in OBJECTIVES for s in SITES if l in ("L0", "L4") or s == SITES[-1]
]
CASES = [A] + [l + "_" + s for l, s in ARMS]
TARGET = 0.003
TOL = 0.05
TRIALS = 7
EPS = 1e-12


def rms(x):
    return x.square().mean().sqrt()


def cosine(x, y):
    den = x.norm() * y.norm()
    return float((x * y).sum() / den) if den > EPS else None


def signed_sobel(x, sobel):
    return F.conv2d(x, torch.cat((sobel.weightx, sobel.weighty)), padding=1)


def magnitude(g):
    return g.square().sum(1, keepdim=True).clamp_min(EPS).sqrt()


def targets(opt, sar, losses, zones):
    mask = sar > 0
    o, s = (signed_sobel(x, losses.sobel) for x in (opt, sar))
    ti = torch.where(mask, torch.maximum(opt, sar), opt)
    tg = torch.where(
        mask, torch.maximum(losses.sobel(opt), losses.sobel(sar)), losses.sobel(opt)
    )
    gap = (losses.sobel(ti) - tg).abs()
    valid = zones["valid"]
    # Independent proxy: source target incompatibility, without consulting fused pixels.
    mismatch = valid & (gap > 0.05) & (gap > 0.25 * tg)
    upper = torch.maximum(magnitude(o), magnitude(s))
    conflict_weight = (gap / (tg + 0.05)).clamp(0, 1) * valid.float()
    return dict(
        ti=ti,
        tg=tg,
        gap=gap,
        mismatch=mismatch,
        upper=upper,
        o=o,
        s=s,
        valid=valid,
        weight=conflict_weight,
        zones=zones,
    )


def components(y, t, sobel):
    g = signed_sobel(y, sobel)
    amp = magnitude(g)
    intensity = (y - t["ti"]).abs()
    grad = (g.abs().sum(1, keepdim=True) - t["tg"]).abs()
    over = (F.relu(amp - t["upper"]) * t["valid"]).mean()
    direction = y.new_zeros(())
    keep = y.new_zeros(())
    for src, private in (("o", "opt_private"), ("s", "sar_private")):
        ref = t[src]
        strength = magnitude(ref)
        projection = (g * ref).sum(1, keepdim=True).abs() / strength
        # Perpendicular magnitude ignores edge polarity and has bounded gradients.
        perp = (g[:, 0:1] * ref[:, 1:2] - g[:, 1:2] * ref[:, 0:1]).abs() / strength
        reliable = (strength > 0.04) & t["valid"]
        direction = (
            direction
            + (perp * reliable * (t["zones"]["shared"] | t["zones"][private])).mean()
        )
        keep = (
            keep
            + (
                F.relu(0.85 * strength - projection) * reliable * t["zones"][private]
            ).mean()
        )
    return dict(
        intensity=intensity.mean(),
        gradient=grad.mean(),
        over=over,
        direction=direction,
        keep=keep,
        coordinated=(intensity * (1 - 0.5 * t["weight"])).mean()
        + 10 * (grad * (1 - 0.5 * t["weight"])).mean(),
    )


def objective_vectors(y, t, losses, opt, sar):
    with torch.enable_grad():
        leaf = y.detach().requires_grad_()
        vals = components(leaf, t, losses.sobel)
        original = losses.fusion_old(opt, sar, leaf, (sar > 0).float(), 10.0)[0]
        torch.testing.assert_close(
            vals["intensity"] + 10 * vals["gradient"], original, rtol=1e-5, atol=1e-6
        )
        vectors = {
            k: torch.autograd.grad(v, leaf, retain_graph=True)[0]
            for k, v in vals.items()
        }
        v0 = vectors["intensity"] + 10 * vectors["gradient"]
        torch.testing.assert_close(
            v0, torch.autograd.grad(original, leaf)[0], rtol=1e-5, atol=1e-8
        )
    # Freeze relative weights per scene before intervention. Bound the multiplier of sparse terms.
    scales = {
        k: float((0.35 * rms(v0) / rms(vectors[k]).clamp_min(EPS)).clamp_max(50))
        for k in ("over", "direction", "keep")
    }
    u, v, w = [scales[k] * vectors[k] for k in scales]
    objectives = dict(
        L0=v0,
        L1=v0 + u,
        L2=v0 + v,
        L3=v0 + w,
        L4=v0 + u + v + w,
        L5=vectors["coordinated"],
        I=vectors["intensity"],
        G=10 * vectors["gradient"],
    )
    return objectives, vectors, scales


def conflicts(scene, y, t, grads, sobel):
    gi, gg = grads["intensity"], 10 * grads["gradient"]
    g = signed_sobel(y.detach(), sobel)
    # Regions overlap; prevalence is relative to that region, not a partition.
    for label, mask in {
        **t["zones"],
        "mismatch": t["mismatch"],
        "compatible": t["valid"] & ~t["mismatch"],
    }.items():
        if not mask.any():
            continue
        x, z = gi[mask], gg[mask]
        active = (x.abs() > EPS) & (z.abs() > EPS)
        yield (
            scene,
            label,
            int(mask.sum()),
            float(t["gap"][mask].mean()),
            float(t["mismatch"][mask].float().mean()),
            int(active.sum()),
            float(((x * z)[active] < 0).float().mean()) if active.any() else None,
            cosine(x, z),
            float((magnitude(g) > t["upper"])[mask].float().mean()),
            float((y.detach() - t["ti"]).abs()[mask].mean()),
            float((sobel(y.detach()) - t["tg"]).abs()[mask].mean()),
        )


class Graph:
    """Reconstruct the original forward path and expose the activation sites."""

    def __init__(self, models, opt, sar):
        from train_OS import encode_source_pair

        self.opt = opt
        self.bf, self.df = models["base_fuse"], models["detail_fuse"]
        self.dec = getattr(models["decoder"], "module", models["decoder"])
        with torch.no_grad():
            bo, do, bs, ds = encode_source_pair(models["encoder"], opt, sar)
        joint = torch.cat((bo + bs, do + ds), 1).requires_grad_()
        b, d = joint.chunk(2, 1)
        fused = torch.cat((self.bf(b), self.df(d)), 1)
        reduced = self.dec.reduce_channel(fused)
        logits = self.logits(reduced)
        self.x = (b, d, joint, fused, reduced, logits, self.dec.sigmoid(logits))

    def logits(self, x):
        return self.dec.output(self.dec.encoder_level2(x)) + self.opt

    @torch.no_grad()
    def render(self, j, value):
        if j == 6:
            return value.clamp(0, 1)
        if j < 2:
            b, d = self.x[3].chunk(2, 1)
            value = (
                torch.cat((self.bf(value), d), 1)
                if j == 0
                else torch.cat((b, self.df(value)), 1)
            )
        elif j == 2:
            b, d = value.chunk(2, 1)
            value = torch.cat((self.bf(b), self.df(d)), 1)
        if j <= 3:
            value = self.dec.reduce_channel(value)
        if j <= 4:
            value = self.logits(value)
        return self.dec.sigmoid(value)

    def pull(self, vector):
        return (
            *torch.autograd.grad(
                self.x[-1], self.x[:-1], grad_outputs=vector, retain_graph=True
            ),
            vector,
        )


def calibrate(render, initial, cap, target=TARGET, trials=TRIALS):
    """Only the observed RMS selects the step. Never consult quality metrics."""
    lo, hi = 0.0, None
    step = min(initial, cap)
    best = None
    for n in range(trials):
        observed, payload = render(step)
        if not np.isfinite(observed):
            raise ValueError("Nonfinite Y response")
        err = abs(observed - target)
        if best is None or err < best[0]:
            best = (err, observed, step, payload)
        if err <= target * 0.01:
            break
        if observed < target:
            lo = step
            if step >= cap:
                break
        else:
            hi = step
        estimate = step * target / max(observed, EPS)
        if hi is None:
            step = min(cap, step * 8, estimate)
        else:
            step = max(lo + 0.05 * (hi - lo), min(hi - 0.05 * (hi - lo), estimate))
    err, observed, step, payload = best
    return observed, step, payload, n + 1, err <= TOL * target


def objective_values(v, scales):
    base = v["intensity"] + 10 * v["gradient"]
    a, b, c = [scales[k] * v[k] for k in scales]
    return dict(
        L0=base,
        L1=base + a,
        L2=base + b,
        L3=base + c,
        L4=base + a + b + c,
        L5=v["coordinated"],
        I=v["intensity"],
        G=10 * v["gradient"],
    )


def error_maps(y, t, sobel):
    return (
        (y - t["ti"]).abs(),
        (sobel(y) - t["tg"]).abs(),
        (magnitude(signed_sobel(y, sobel)) > t["upper"]).float(),
    )


def probe(models, losses, opt, sar, col, s, scene, work, smoke, check):
    import cv2
    from test_OS import forward_variant
    from run_dcfd_frozen import quantize
    from diagnose_lwpd_e2_gate_causality import compose_rgb_y

    valid, masks, _, _ = p.evidence(col[:, :, 0], s)
    zones = {
        k: torch.as_tensor(x, device=opt.device)[None, None]
        for k, x in dict(valid=valid, **masks).items()
    }
    t = targets(opt, sar, losses, zones)
    graph = Graph(models, opt, sar)
    y = graph.x[-1].detach()
    if check:
        with torch.no_grad():
            torch.testing.assert_close(
                y,
                forward_variant(models, "original", opt, sar)[0],
                atol=1e-6,
                rtol=1e-6,
            )
            for j, x in enumerate(graph.x):
                torch.testing.assert_close(y, graph.render(j, x), atol=1e-6, rtol=1e-6)
    anchor, ref = compose_rgb_y(quantize(y), col)
    files = {}

    def save(k, bgr, expected):
        path = work / k / "rgb" / f"{scene}.png"
        ok, encoded = cv2.imencode(".png", bgr)
        if not ok:
            raise ValueError("Encoding failed")
        p.atomic_rgb(path, encoded.tobytes())
        files[k] = (path, hashlib.sha256(expected.tobytes()).hexdigest())

    if smoke:
        save(A, anchor, ref)
    else:
        path = q.P1 / A / "rgb" / f"{scene}.png"
        np.testing.assert_array_equal(
            cv2.imread(str(path)), anchor, err_msg="E16 RGB differs: " + scene
        )
        files[A] = (path, hashlib.sha256(ref.tobytes()).hexdigest())
    vec, g, scales = objective_vectors(y, t, losses, opt, sar)
    cr = list(conflicts(scene, y, t, g, losses.sobel))
    before = components(y, t, losses.sobel)
    base = objective_values(before, scales)
    pull_i, pull_g = graph.pull(g["intensity"]), graph.pull(10 * g["gradient"])
    site_rows = []
    for site, gi, gg in zip(SITES, pull_i, pull_g):
        site_rows.append(
            (
                scene,
                site,
                cosine(gi, gg),
                float(rms(gi)),
                float(rms(gg)),
                float(rms(gi + gg) / (rms(gi) + rms(gg) + EPS)),
            )
        )
    del pull_i, pull_g
    measure = []
    zone_changes = []
    original_maps = error_maps(y, t, losses.sobel)
    for obj, vector in vec.items():
        directions = (
            graph.pull(vector)
            if obj in ("L0", "L4")
            else (None,) * (len(SITES) - 1) + (vector,)
        )
        for j, (site, gradient) in enumerate(zip(SITES, directions)):
            if gradient is None:
                continue
            k = obj + "_" + site
            x = graph.x[j].detach()
            scale = max(float(rms(x)), 1e-5)
            direction = -gradient / rms(gradient).clamp_min(EPS)

            def render(step):
                result = graph.render(j, x + step * direction)
                bgr, out = compose_rgb_y(quantize(result), col)
                dy = (out.astype(np.float64) - ref) / 255.0
                return float(np.sqrt(np.mean(dy**2))), (result, bgr, out)

            observed, step, (result, bgr, out), n, ok = calibrate(
                render,
                TARGET if j == 6 else 0.012 if j == 5 else 0.002 * scale,
                0.05 if j == 6 else 0.25 if j == 5 else 0.15 * scale,
            )
            save(k, bgr, out)
            after = components(result, t, losses.sobel)
            dy = torch.as_tensor(
                (out.astype(np.float32) - ref) / 255.0, device=opt.device
            )[None, None]
            maps = error_maps(result, t, losses.sobel)
            for label, mask in (
                ("mismatch", t["mismatch"]),
                ("compatible", t["valid"] & ~t["mismatch"]),
            ):
                if mask.any():
                    zone_changes.append(
                        (
                            scene,
                            k,
                            label,
                            int(mask.sum()),
                            *[
                                float((v - u)[mask].mean())
                                for u, v in zip(original_maps, maps)
                            ],
                        )
                    )
            measure.append(
                (
                    scene,
                    k,
                    obj,
                    site,
                    observed,
                    int(ok),
                    n,
                    step,
                    step / scale,
                    float(rms(result - y)),
                    cosine(result - y, -vector),
                    cosine(dy, -vector),
                    float(base[obj]),
                    float(objective_values(after, scales)[obj] - base[obj]),
                    *(float(after[key] - before[key]) for key in before),
                    *scales.values(),
                )
            )
    return files, measure, cr, site_rows, zone_changes


def infer(work, m, selected, workers, smoke):
    from train_OS import seed_everything, OpticalSARLosses
    from test_OS import load_variant_models
    from run_dcfd_frozen import source_pair, device_identity
    from run_e2_iccr_validation import cuda_device
    from run_e2_aspr_pilot import METRICS

    seed_everything(42)
    device = cuda_device("cuda")
    losses = OpticalSARLosses().to(device).eval().requires_grad_(False)
    with torch.serialization.safe_globals([WindowsPath]):
        models, actual = load_variant_models(p.CKPT, "cuda", requested="original")
    if actual != "original":
        raise ValueError("Wrong architecture")
    for model in models.values():
        model.eval().requires_grad_(False)
    ids = [r["scene"] for r in selected]
    cached = {} if smoke else p.archive(set(ids), METRICS)
    for k in CASES:
        if smoke or k != A:
            (work / k / "rgb").mkdir(parents=True)
        else:
            (work / k).mkdir()
    data, regions, pending = {}, {}, {}
    reach, conflict, site, changes = [], [], [], []

    def drain():
        for future in wait(pending, return_when=FIRST_COMPLETED).done:
            i = pending.pop(future)
            data[i], regions[i], _ = future.result()

            print("Scored", len(data), "/", len(ids), i, flush=True)

    with ThreadPoolExecutor(max_workers=workers, initializer=p.init_worker) as pool:
        for ix, r in enumerate(selected):
            i = r["scene"]
            pair = p.image_pair(m, i)
            if not smoke and [sha(f) for f in pair] != r["source_sha256"]:
                raise ValueError("Source mismatch " + i)
            _, s, col, (opt, sar) = source_pair(pair, device)
            files, measures, cr, sr, zc = probe(
                models, losses, opt, sar, col, s, i, work, smoke, ix == 0
            )
            reach.extend(measures)
            conflict.extend(cr)
            site.extend(sr)
            changes.extend(zc)
            pending[pool.submit(p.score_scene, pair, files, cached.get(i))] = i
            if len(pending) >= workers * 2:
                drain()
        while pending:
            drain()
    rows(
        work / "reach.csv",
        (
            "scene",
            "case",
            "objective",
            "site",
            "rgb_y_rms",
            "matched",
            "trials",
            "step",
            "relative_step",
            "float_rms",
            "float_cos",
            "saved_cos",
            "objective_before",
            "objective_delta",
            "delta_intensity",
            "delta_gradient",
            "delta_over",
            "delta_direction",
            "delta_keep",
            "delta_coordinated",
            "weight_over",
            "weight_direction",
            "weight_keep",
        ),
        reach,
    )
    rows(
        work / "conflict_regions.csv",
        (
            "scene",
            "region",
            "pixels",
            "mean_gap",
            "mismatch_fraction",
            "active",
            "opposed_fraction",
            "cosine",
            "overshoot",
            "intensity_error",
            "gradient_error",
        ),
        conflict,
    )
    rows(
        work / "regional_response.csv",
        (
            "scene",
            "case",
            "region",
            "pixels",
            "delta_intensity_mae",
            "delta_gradient_mae",
            "delta_overshoot",
        ),
        changes,
    )
    rows(
        work / "conflict_sites.csv",
        (
            "scene",
            "site",
            "cosine",
            "intensity_rms",
            "weighted_gradient_rms",
            "retained_ratio",
        ),
        site,
    )
    return data, regions, device_identity(device)


def contrasts():
    pairs = [(A, k) for k in CASES[1:]]
    for l in ("L0", "L4"):
        pairs.extend((l + "_" + SITES[-1], l + "_" + s) for s in SITES[:-1])
        pairs.extend(
            (l + "_" + lft, l + "_" + right)
            for lft, right in zip(SITES[1:-2], SITES[2:-1])
        )
        pairs.append((l + "_" + SITES[0], l + "_" + SITES[2]))
    pairs.extend(("L0_" + s, "L4_" + s) for s in SITES[:-1])
    pairs.extend(("L0_" + SITES[-1], l + "_" + SITES[-1]) for l in OBJECTIVES[1:])
    pairs.append(("I_A6_image", "G_A6_image"))
    return pairs


def grouped(work, source, key, columns):
    raw = q.table(work / source)
    summary = []
    for group in sorted({r[key] for r in raw}):
        subset = [r for r in raw if r[key] == group]
        for col in columns:
            v = np.array([float(r[col]) for r in subset if r[col]])
            if len(v):
                summary.append(
                    (group, col, len(v), v.mean(), np.median(v), np.mean(v < 0))
                )
    rows(
        work / (source[:-4] + "_summary.csv"),
        (key, "stat", "n", "mean", "median", "negative_fraction"),
        summary,
    )


def reports(work, selected, data, regions):
    from run_e2_aspr_pilot import summarize, METRICS

    ids = [r["scene"] for r in selected]
    pairs = contrasts()
    passed = q.guards(work, ids, CASES, regions)
    outputs = {k: [data[i][k] for i in ids] for k in CASES}
    means = summarize(
        work, ids, outputs, pairs, diagnostic_fields=(), source_metrics=p.EXTRA
    )
    write(work / "registry_metrics.json", means)
    raw = q.table(work / "reach.csv")
    hit = {(r["scene"], r["case"]): bool(int(r["matched"])) for r in raw}
    match = np.array([[k == A or hit[i, k] for k in CASES] for i in ids])
    x = np.array([[data[i][k][0] for k in CASES] for i in ids], float)
    good = np.isfinite(x).all(1)
    rng = np.random.default_rng(20261219)
    result = []
    for left, right in pairs:
        a, b = CASES.index(left), CASES.index(right)
        for j, key in enumerate(METRICS):
            keep = good[:, j] & match[:, a] & match[:, b]
            v = x[keep, b, j] - x[keep, a, j]
            n = len(v)
            ci = (
                np.quantile(v[rng.integers(n, size=(2000, n))].mean(1), [0.025, 0.975])
                if n > 1
                else (None, None)
            )
            result.append(
                (
                    left,
                    right,
                    key,
                    n,
                    v.mean() if n else None,
                    *ci,
                    int((v * (-1 if key == "Nabf" else 1) > 0).sum()),
                )
            )
    rows(
        work / "matched_pairs.csv",
        (
            "control",
            "candidate",
            "metric",
            "matched_n",
            "delta",
            "ci_low",
            "ci_high",
            "wins",
        ),
        result,
    )
    overview = []
    for j, k in enumerate(CASES[1:], 1):
        group = [r for r in raw if r["case"] == k]
        delta = lambda key: means[k].get(key, np.nan) - means[A].get(key, np.nan)
        overview.append(
            (
                k,
                int(match[:, j].sum()),
                int((~passed[:, j]).sum()),
                np.mean([float(r["rgb_y_rms"]) for r in group]),
                (
                    np.median([float(r["saved_cos"]) for r in group if r["saved_cos"]])
                    if any(r["saved_cos"] for r in group)
                    else None
                ),
                sum(float(r["objective_delta"]) < 0 for r in group),
                *(
                    delta(key)
                    for key in (
                        "MI",
                        "FMI",
                        "Qabf",
                        "Nabf",
                        "VIF",
                        "SCD",
                        "SSIM",
                        "MS_SSIM",
                    )
                ),
            )
        )
    rows(
        work / "regional_scene.csv",
        ("scene", "case", "scale", "zone", "reference", "pixels", *p.REG),
        (
            (i, k, *tag, *value)
            for i in ids
            for k in CASES
            for tag, value in regions[i][k].items()
        ),
    )
    rows(
        work / "overview.csv",
        (
            "case",
            "matched_n",
            "guard_fail_or_missing",
            "mean_rms",
            "median_saved_cos",
            "loss_improved_n",
            "delta_MI",
            "delta_FMI",
            "delta_Qabf",
            "delta_Nabf",
            "delta_VIF",
            "delta_SCD",
            "delta_SSIM",
            "delta_MS_SSIM",
        ),
        overview,
    )
    grouped(
        work,
        "conflict_sites.csv",
        "site",
        ("cosine", "intensity_rms", "weighted_gradient_rms", "retained_ratio"),
    )
    grouped(
        work,
        "conflict_regions.csv",
        "region",
        (
            "pixels",
            "mean_gap",
            "mismatch_fraction",
            "opposed_fraction",
            "cosine",
            "overshoot",
            "intensity_error",
            "gradient_error",
        ),
    )
    grouped(
        work,
        "reach.csv",
        "case",
        (
            "matched",
            "relative_step",
            "float_cos",
            "saved_cos",
            "objective_delta",
            "delta_intensity",
            "delta_gradient",
            "delta_over",
            "delta_direction",
            "delta_keep",
        ),
    )
    # How often does a lower proxy loss actually improve the final image?
    loss_down = {(r["scene"], r["case"]): float(r["objective_delta"]) < 0 for r in raw}
    concordance = []
    for arm, k in enumerate(CASES[1:], 1):
        down = np.array([loss_down[i, k] for i in ids])
        for label in ["all", "lt12000", "ge12000"]:
            subset = np.array([label == "all" or r["band"] == label for r in selected])
            for j, key in enumerate(METRICS):
                keep = good[:, j] & match[:, arm] & subset
                delta = (x[:, arm, j] - x[:, 0, j]) * (-1 if key == "Nabf" else 1)
                use = keep & down
                concordance.append(
                    (
                        k,
                        label,
                        key,
                        int(keep.sum()),
                        int(use.sum()),
                        int((use & (delta > 0)).sum()),
                        int((use & (delta < 0)).sum()),
                        float(delta[use].mean()) if use.any() else None,
                    )
                )
    rows(
        work / "loss_vs_quality.csv",
        (
            "case",
            "band",
            "metric",
            "matched_n",
            "loss_down",
            "loss_down_quality_up",
            "loss_down_quality_down",
            "mean_oriented_gain_if_loss_down",
        ),
        concordance,
    )
    print("Matched per arm:", match.sum(0).tolist(), flush=True)


def register(output, digest):
    from run_e2_matched_no_pac import register_many

    meta = p.read(output / "run_metadata.json")
    custom = output / "selected_split_manifest.json"
    if (
        meta["protocol_sha256"] != digest
        or p.sha(custom) != meta["selected_sha256"]
        or meta["mode"] != "val160"
    ):
        raise ValueError("Wrong run identity")
    group = "QXS-CDDFUSE-P3-REACH-" + digest[:12]
    means = p.read(output / "registry_metrics.json")
    entries = []
    for k, scores in means.items():
        entries.append(
            dict(
                id=f"{group}-{k}",
                comparable_group=group,
                method="P3 diagnostic " + k,
                task="diagnostic",
                status="validation_complete",
                dataset="QXS-SAROPT",
                split="val",
                offset=0,
                sample_count=p.N,
                split_manifest=custom.as_posix(),
                split_manifest_sha256=p.sha(custom),
                checkpoint=p.CKPT.as_posix(),
                checkpoint_sha256=p.CKPT_SHA,
                result_dir=(output / k).as_posix(),
                raw_metrics=(output / k / "metrics.csv").as_posix(),
                metadata_path=(output / "run_metadata.json").as_posix(),
                metrics=scores,
                metric_profile="paper",
                output_policy="saved_rgb_uint8_then_y",
                metric_source=dict(
                    type="json_paths",
                    path=(output / "registry_metrics.json").as_posix(),
                    paths={j: [k, j] for j in scores},
                ),
            )
        )
    register_many(entries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("preflight", "smoke", "all", "register"))
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=4)
    parser.add_argument("--device", choices=["cuda"], default="cuda")
    parser.add_argument("--metric-profile", choices=["paper"], default="paper")
    args = parser.parse_args()
    smoke = args.mode == "smoke"
    m, selected, _, _ = prev.prepare(smoke)
    parent = prev.ROOT / ("eval_" + PARENT[:12])
    meta = read(parent / "run_metadata.json")
    config = p.CKPT.parent / "config.json"
    cfg = read(config)
    if (
        meta["protocol_sha256"] != PARENT
        or meta["checkpoint_sha256"] != p.CKPT_SHA
        or meta["mode"] != "val160"
        or (
            not smoke
            and [r["scene"] for r in meta["selected"]] != [r["scene"] for r in selected]
        )
        or cfg["stage2_gradient_weight"] != 10
        or cfg["invalid_threshold"] != 0
        or cfg["variant"] != "old_baseline"
    ):
        raise ValueError("Wrong P2-C cohort or E16 loss settings")
    spec = dict(
        parent=PARENT,
        checkpoint=p.CKPT_SHA,
        plan=q.LOCK,
        code=sha(__file__),
        dependencies=p.provenance(),
        implementation={
            str(Path(f).name): sha(f)
            for f in (prev.__file__, q.__file__, "utils/loss.py", config)
        },
        archive={
            f: sha(p.ARCHIVE / "control_e16" / f)
            for f in ("metrics.csv", "diagnostics.csv")
        },
        cases=CASES,
        step_count=1,
        target=TARGET,
        relative_tolerance=TOL,
        trials=TRIALS,
        guards=p.GUARDS,
    )
    digest = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    output = ROOT / (("smoke_" + uuid4().hex[:12]) if smoke else "eval_" + digest[:12])
    if args.mode == "register":
        register(output, digest)
        return
    from run_e2_iccr_validation import cuda_device

    if sha(p.CKPT) != p.CKPT_SHA:
        raise ValueError("Wrong E16")
    print("Ready", cuda_device("cuda"), len(selected), "scenes", output, flush=True)
    if args.mode == "preflight":
        return
    work = p.stage_dir(output)
    write(work / "protocol.json", spec)
    custom = work / "selected_split_manifest.json"
    write(
        custom,
        dict(
            dataset="QXS-SAROPT",
            optical_dir=m["optical_dir"],
            sar_dir=m["sar_dir"],
            source_manifest=p.MANIFEST.as_posix(),
            source_manifest_sha256=p.SPLIT_SHA,
            splits=dict(train=[], val=[r["scene"] for r in selected], test=[]),
        ),
    )
    data, regions, device = infer(work, m, selected, args.workers, smoke)
    reports(work, selected, data, regions)
    write(
        work / "run_metadata.json",
        dict(
            mode="smoke" if smoke else "val160",
            protocol_sha256=digest,
            checkpoint=p.CKPT.as_posix(),
            checkpoint_sha256=p.CKPT_SHA,
            split="val",
            selected_sha256=sha(custom),
            selected=selected,
            device=device,
            metric_profile="paper",
            output_policy="saved_rgb_uint8_then_y",
            baseline_rgb=(q.P1 / A / "rgb").as_posix(),
            baseline_metrics=(p.ARCHIVE / "control_e16").as_posix(),
            common_finite_counts={
                k: len(selected) - len(v)
                for k, v in read(work / "excluded_scene_ids.json").items()
            },
        ),
    )
    work.rename(output)
    print("Results:", output, flush=True)
    if not smoke:
        register(output, digest)


if __name__ == "__main__":
    main()
