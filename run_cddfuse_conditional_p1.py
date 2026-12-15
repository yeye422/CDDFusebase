"""Frozen P1: scene-conditioned optical Base and SAR Detail. QXS validation only."""

import argparse
import csv
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import hashlib
import json
import os
from pathlib import Path, WindowsPath
from uuid import uuid4


for name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(name, "1")
import numpy as np

ROOT = Path("test_result/cddfuse_conditional_p1_v1")
PLAN = ROOT / "plan"
P0 = Path("test_result/cddfuse_blind_branch_v1/input_plan_v1/plan.json")
P0_SHA = "90b2013080413ea609a72a419994025f22717595476946a8058cfbc562687680"
ARCHIVE = Path("test_result/lwpd_frozen_val_fast_v1/val1000_seed42_switch_20261215")
N, SEED = 160, 20261216
EPS, MIN_REGION = 1e-8, 32
BASELINE = "e16_unchanged"
CASES = (
    BASELINE,
    "fixed_base",
    "fixed_detail",
    "fixed_joint",
    "adaptive_base",
    "adaptive_detail",
    "adaptive_joint",
    "shuffled_joint",
)
EXTRA = (
    "overshoot_fraction",
    "mean_gradient_excess",
    "Nabf_optical_term",
    "Nabf_sar_term",
)
DATA = Path("../datasets/QXSLAB_SAROPT")
MANIFEST = DATA / "splits/cddfuse_8000_1000_1000_seed20260924.json"
SPLIT_SHA = "0d540ce16f7fc1a31c16e227ac48100edd6e9a37fd4a01dbf928c46a07954fbd"
CKPT = Path("models/cddfuse_control_train8000_fullimage_amp_v1/seed42/epoch_016.pth")
CKPT_SHA = "f37184095f2ced2d7e20c555369392eb50d39bf1b1fd5d742f4da94429fdc0b9"
AUDIT64 = Path("models/e2_scratch_source_interval_pilot_v1/seed42/pilot_manifest.json")
AUDIT64_SHA = "2fdef610f5a548f4f55260b3dbf4766cae7bed151e6a28bd6b5743800ef27ca9"
AUDIT16 = Path(
    "test_result/lwpd_e2_baseline_diagnostics_v1/val16/offset200/gradient/run_metadata.json"
)
KNOWN = "522 12276 11502 17729 16797 14550 18983 211 3513 7179 10792 1809 13488 19006 10737 4817 12769".split()
ZONES = ("shared", "disagreement", "opt_private", "sar_private", "fine_texture")
REG = (
    "signed_projection_ratio",
    "unsigned_projection_ratio",
    "unoriented_alignment",
    "opposite_source_polarity_fraction",
    "anchor_polarity_flip_fraction",
    "gradient_overshoot_fraction",
)
SCALES = {"coarse": 1.6, "fine": 0.7}
GUARDS = (
    ("coarse", "shared", "opt", "unsigned_projection_ratio", 0.02),
    ("coarse", "shared", "sar", "unsigned_projection_ratio", 0.02),
    ("fine", "opt_private", "opt", "unoriented_alignment", 0.01),
    ("fine", "sar_private", "sar", "unoriented_alignment", 0.01),
)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, obj):
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def rows(path, columns, records):
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        out = csv.writer(fh)
        out.writerow(columns)
        out.writerows(records)


def split_info():
    if sha(MANIFEST) != SPLIT_SHA or sha(AUDIT64) != AUDIT64_SHA:
        raise ValueError("Locked val1000 or former val64 split checksum changed")
    m = read(MANIFEST)
    valid = list(map(str, m["splits"]["val"]))
    other = set(map(str, m["splits"]["train"])) | set(map(str, m["splits"]["test"]))
    prior = {str(x) for x in read(AUDIT64)["splits"]["val"]}
    if (
        len(valid) != 1000
        or len(set(valid)) != 1000
        or set(valid) & other
        or len(prior) != 64
    ):
        raise ValueError("Invalid fixed folds")
    audit16 = (
        {str(x) for x in read(AUDIT16)["scene_ids"]} if AUDIT16.is_file() else set()
    )
    if audit16 and (len(audit16) != 16 or not audit16 <= set(valid)):
        raise ValueError("Expected archived val16 scene IDs")
    excluded = set(KNOWN) | prior | audit16
    history = dict(
        manual=sorted(KNOWN, key=int),
        val64=sorted(prior, key=int),
        val16=sorted(audit16, key=int),
        excluded_in_val=sorted(excluded & set(valid), key=int),
        val16_archive_sha256=sha(AUDIT16) if audit16 else None,
    )
    return m, valid, excluded, history


def image_pair(m, scene):
    return tuple(DATA / m[key] / f"{scene}.png" for key in ("optical_dir", "sar_dir"))


def grad(image, sigma):
    import cv2
    import numpy as np

    smooth = cv2.GaussianBlur(image, (0, 0), sigma)
    gx = cv2.Sobel(smooth, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(smooth, cv2.CV_64F, 0, 1, ksize=3)
    return gx, gy, np.hypot(gx, gy)


def evidence(optical, sar):
    """Raw-source geometry only; no output, weights or annotations."""
    import cv2
    import numpy as np

    o, s = (x.astype(np.float64) / 255.0 for x in (optical, sar))
    valid = cv2.erode(
        (sar != 0).astype(np.uint8),
        np.ones((11, 11), np.uint8),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    ).astype(bool)
    empty = {k: np.zeros(o.shape, dtype=bool) for k in ZONES}
    refs = {k: (grad(o, scale), grad(s, scale)) for k, scale in SCALES.items()}
    if valid.sum() < 1024:
        return valid, empty, refs, None

    def q(im, q_):
        return float(np.quantile(im[valid], q_))

    co, cs = refs["coarse"]
    fo, fs = refs["fine"]
    strong_o = (co[2] >= max(q(co[2], 0.78), 0.012)) & valid
    strong_s = (cs[2] >= max(q(cs[2], 0.78), 0.012)) & valid
    both = strong_o & strong_s
    cos = np.clip(abs(co[0] * cs[0] + co[1] * cs[1]) / (co[2] * cs[2] + EPS), 0, 1)
    shared, disagree = both & (cos >= 0.85), both & (cos <= 0.55)
    private_o = strong_o & (cs[2] <= q(cs[2], 0.62))
    private_s = strong_s & (co[2] <= q(co[2], 0.62))
    xx, yy, xy = (
        cv2.GaussianBlur(v, (0, 0), 1.3)
        for v in (fs[0] ** 2, fs[1] ** 2, fs[0] * fs[1])
    )
    coherence = np.hypot(xx - yy, 2 * xy) / (xx + yy + EPS)
    low = cv2.GaussianBlur(s, (0, 0), 1.2)
    residual = cv2.GaussianBlur(np.abs(s - low), (0, 0), 0.7) / np.maximum(low, 0.05)
    texture = (
        valid
        & (residual >= max(q(residual, 0.78), 0.012))
        & (fo[2] <= q(fo[2], 0.60))
        & (coherence < 0.55)
    )
    zones = dict(
        shared=shared,
        disagreement=disagree,
        opt_private=private_o,
        sar_private=private_s,
        fine_texture=texture,
    )
    n, b = int(valid.sum()), int(both.sum())
    counts = {f"{name}_pixels": int(reg.sum()) for name, reg in zones.items()}
    d = counts["disagreement_pixels"] / max(b, 1)
    a = counts["shared_pixels"] / max(b, 1)
    t = float(np.sum(np.minimum(residual[texture], q(residual, 0.98)))) / n
    stats = dict(
        valid_frac=n / valid.size,
        coarse_both_frac=b / n,
        both_pixels=b,
        opt_contrast=q(o, 0.90) - q(o, 0.10),
        sar_contrast=q(s, 0.90) - q(s, 0.10),
        coarse_disagreement=d,
        coarse_alignment=a,
        sar_fine_texture=t,
        **counts,
    )
    return valid, zones, refs, stats


def stage_dir(destination):
    if destination.exists():
        raise FileExistsError(f"Refuse to overwrite existing result: {destination}")
    work = destination.with_name(f".{destination.name}-pending-{uuid4().hex}")
    work.mkdir(parents=True)
    return work


def sources(op, sp):
    import cv2

    optical = cv2.imread(str(op), cv2.IMREAD_COLOR)
    sar = cv2.imread(str(sp), cv2.IMREAD_GRAYSCALE)
    if optical is None or sar is None or optical.shape[:2] != sar.shape:
        raise ValueError(f"Cannot decode matched source pair: {op}, {sp}")
    return cv2.cvtColor(optical, cv2.COLOR_BGR2YCrCb)[:, :, 0], sar


def score_one(path, pair, expected_y):
    import cv2
    import numpy as np
    from utils.Evaluator import PaperEvaluator as Paper

    # Exactly the original rgb_y(): OpenCV disk read, unchanged 3-channel uint8, YCrCb Y.
    bgr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if bgr is None or bgr.dtype != np.uint8 or bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError(f"Expected saved 8-bit RGB: {path}")
    y = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)[:, :, 0]
    if expected_y and hashlib.sha256(y.tobytes()).hexdigest() != expected_y:
        raise ValueError(f"RGB roundtrip differs from generated Y: {path}")
    optical, sar = sources(*pair)
    vec = Paper.metric_vector(y, optical, sar)
    # Same legacy Nabf split as diagnose_lwpd_frozen_val.overshoot().
    (gf, af), (go, ao), (gs, ass) = [
        Paper.Qabf_getArray(Paper._float_image(x)) for x in (y, optical, sar)
    ]
    excess = gf - np.maximum(go, gs)
    mask = excess > 0
    denom = np.sum(go + gs)
    terms = [
        (
            float(np.sum(mask * (1.0 - Paper.Qabf_getQabf(a, g, af, gf)) * g) / denom)
            if denom > Paper._EPS
            else 0.0
        )
        for g, a in ((go, ao), (gs, ass))
    ]
    if not np.isclose(
        sum(terms), vec[Paper.METRIC_NAMES.index("Nabf")], rtol=1e-6, atol=1e-8
    ):
        raise ValueError("Legacy Nabf components do not sum to the reported scalar")
    diag = (float(mask.mean()), float(np.maximum(excess, 0).mean()), *terms)
    return vec, diag, os.getpid()


def atomic_rgb(path, data):
    if path.exists():
        raise FileExistsError(path)
    part = path.with_suffix(".png.part")
    with part.open("xb") as fh:
        fh.write(data)
    part.rename(path)


def region_values(fused, anchor, references, mask, reference):
    import numpy as np

    gx, gy, gmag = fused
    ax, ay, amag = anchor
    sx, sy, smag = references[reference]
    maximum = np.maximum(references[0][2], references[1][2])
    keep = mask & (smag > EPS)
    n = int(keep.sum())
    if n < MIN_REGION:
        return n, *([None] * len(REG))
    dot = (gx[keep] * sx[keep] + gy[keep] * sy[keep]) / smag[keep]
    before = (ax[keep] * sx[keep] + ay[keep] * sy[keep]) / smag[keep]
    denominator = float(smag[keep].sum())
    # Flat fused pixels contribute zero orientation evidence, not invisible exclusions.
    unitless = np.clip(np.abs(dot) / (gmag[keep] + EPS), 0.0, 1.0)
    anchor_confident = (amag[keep] > EPS) & (np.abs(before) >= 0.5 * amag[keep])
    flip = (
        float(
            np.mean(
                ((dot < -EPS) & (before > EPS) | (dot > EPS) & (before < -EPS))[
                    anchor_confident
                ]
            )
        )
        if anchor_confident.any()
        else None
    )
    return (
        n,
        float(dot.sum() / denominator),
        float(np.abs(dot).sum() / denominator),
        float(unitless.mean()),
        float(np.mean(dot < -EPS)),
        flip,
        float(np.mean(gmag[keep] > maximum[keep])),
    )


def cohort():
    if sha(P0) != P0_SHA:
        raise ValueError("Expected locked P0 plan 90b201308041")
    prior = read(P0)
    m, valid, excluded, _ = split_info()
    excluded.update(prior["candidate_scene_ids"])
    excluded.update(prior["exclusions"]["excluded_in_val"])
    excluded.add("4666")
    pool = sorted(set(valid) - excluded, key=int)
    ids = np.random.default_rng(SEED).choice(pool, N, replace=False).tolist()
    return m, sorted(ids, key=int), prior["quotas"]["cuts"]


def policy(stats, cuts):
    # No image ID, model output or validation metric enters the gain functions.
    if not stats or stats["both_pixels"] < 256 or stats["shared_pixels"] < 128:
        return "unsupported", [0.0, 0.0]

    def ramp(value, low, high):
        return float(np.clip((value - low) / (high - low), 0.0, 1.0))

    d = ramp(stats["coarse_disagreement"], cuts["d_low"], cuts["d_top"])
    t = ramp(stats["sar_fine_texture"], cuts["t_low"], cuts["t_top"])
    if stats["disagreement_pixels"] < 128:
        d = 0.0
    if stats["fine_texture_pixels"] < 128:
        t = 0.0
    # Avoid applying the full two corrections where both cues are strong.
    label = "mixed" if d and t else "disagreement" if d else "texture" if t else "low"
    return label, [0.024 * d * (1 - t), 0.096 * t * (1 - d)]


def allocate(selected, smoke=False):
    rng = np.random.default_rng(SEED + 1)
    avg = np.mean([r["adaptive"] for r in selected], axis=0).tolist()
    for band in sorted({r["band"] for r in selected}):
        block = [r for r in selected if r["band"] == band]
        if len(block) < 2 and not smoke:
            raise ValueError("Too few scenes for within-band shuffle")
        rng.shuffle(block)
        for r, donor in zip(block, block[1:] + block[:1]):
            b, d = r["adaptive"]
            r["donor"] = donor["scene"]
            r["arms"] = dict(
                zip(
                    CASES,
                    [
                        [0.0, 0.0],
                        [avg[0], 0.0],
                        [0.0, avg[1]],
                        avg,
                        [b, 0.0],
                        [0.0, d],
                        [b, d],
                        donor["adaptive"],
                    ],
                )
            )
    if not smoke and (
        min(avg) <= 0 or all(r["adaptive"] == r["arms"][CASES[-1]] for r in selected)
    ):
        raise ValueError("Degenerate conditions; no automatic threshold changes")


def provenance():
    return {
        str(f): sha(f)
        for f in (
            Path(__file__).name,
            "train_OS.py",
            "test_OS.py",
            "net.py",
            "utils/Evaluator.py",
            "run_e2_aspr_pilot.py",
            "run_dcfd_frozen.py",
            "diagnose_lwpd_e2_gate_causality.py",
            "rescore_qxs_test1000_rgb_paper.py",
        )
    }


def build_plan(smoke=False):
    m, ids, cuts = cohort()
    selected = []
    for scene in ["4666"] if smoke else ids:
        pair = image_pair(m, scene)
        stats = evidence(*sources(*pair))[3]
        label, gains = policy(stats, cuts)
        selected.append(
            dict(
                scene=scene,
                band="lt12000" if int(scene) < 12000 else "ge12000",
                stratum=label,
                adaptive=gains,
                stats=stats,
                source_sha256=[sha(f) for f in pair],
            )
        )
    if smoke:
        selected[0]["adaptive"] = [
            0.012,
            0.048,
        ]  # exercise both paths on a single known scene
    allocate(selected, smoke)
    return m, dict(
        selected=selected,
        cuts=cuts,
        seed=SEED,
        p0_sha256=P0_SHA,
        checkpoint_sha256=CKPT_SHA,
        split_sha256=SPLIT_SHA,
        code=provenance(),
    )


def make_plan():
    if PLAN.exists():
        raise FileExistsError(PLAN)
    manifest, plan = build_plan()
    stage = stage_dir(PLAN)
    write(stage / "plan.json", plan)
    digest = sha(stage / "plan.json")
    (stage / "plan.sha256").write_text(digest, encoding="ascii")
    stage.rename(PLAN)
    print("Locked", PLAN, digest, flush=True)
    return manifest, plan, digest


def checked_plan():
    digest = sha(PLAN / "plan.json")
    if digest != (PLAN / "plan.sha256").read_text(encoding="ascii").strip():
        raise ValueError("Plan checksum mismatch")
    m, plan = build_plan()
    if read(PLAN / "plan.json") != plan:
        raise ValueError("Plan, source images, or implementation changed")
    return m, plan, digest


def predictions(models, opt, sar, arms, check):
    import torch
    from train_OS import encode_source_pair
    from test_OS import forward_variant

    with torch.inference_mode():
        bo, do, bs, ds = encode_source_pair(models["encoder"], opt, sar)
        base, detail = {}, {}
        for case, (b, d) in arms.items():
            if b not in base:
                base[b] = models["base_fuse"](bo * (1 - b) + bs)
            if d not in detail:
                detail[d] = models["detail_fuse"](do + ds * (1 - d))
            result = models["decoder"](opt, base[b], detail[d])[0]
            if not torch.isfinite(result).all():
                raise ValueError(f"Nonfinite prediction: {case}")
            if check and case == BASELINE:
                torch.testing.assert_close(
                    result,
                    forward_variant(models, "original", opt, sar)[0],
                    rtol=1e-6,
                    atol=1e-6,
                )
            yield case, result


def archive(ids, metrics):
    meta = read(ARCHIVE / "run_metadata.json")
    if (
        meta["checkpoints"]["control_e16"]["checkpoint_sha256"] != CKPT_SHA
        or meta["split_manifest_sha256"] != SPLIT_SHA
        or meta["metric_profile"] != "paper"
        or meta["output_policy"] != "saved_rgb_uint8_then_y"
        or meta["split"] != "val"
    ):
        raise ValueError("Incompatible original validation archive")

    def table(name, columns):
        with (ARCHIVE / "control_e16" / name).open(encoding="utf-8-sig") as f:
            return {
                r["image"]: tuple(float(r[k] or "nan") for k in columns)
                for r in csv.DictReader(f)
                if r["image"] in ids
            }

    raw, extra = table("metrics.csv", metrics), table("diagnostics.csv", EXTRA)
    return {i: (raw[i], extra[i], ()) for i in ids}


def init_worker():
    import cv2

    cv2.setNumThreads(1)


def score_scene(pair, files, cached):
    import numpy as np
    from rescore_qxs_test1000_rgb_paper import rgb_y

    o, s = sources(*pair)
    valid, zones, refs, _ = evidence(o, s)
    anchor = rgb_y(files[BASELINE][0]).astype(float) / 255.0
    anchor_g = {key: grad(anchor, scale) for key, scale in SCALES.items()}
    scored, reg, y_delta = {}, {}, {}
    by_y = {}
    for case, (f, h) in files.items():
        y = rgb_y(f)
        if hashlib.sha256(y.tobytes()).hexdigest() != h:
            raise ValueError("Y roundtrip mismatch")
        if case == BASELINE and cached is not None:
            by_y[h] = cached
        if h not in by_y:
            by_y[h] = score_one(f, pair, h)
        v, extra, _ = by_y[h]
        scored[case] = (v, extra, ())
        y = y.astype(float) / 255.0
        y_delta[case] = (
            float(np.sqrt(np.mean((y[valid] - anchor[valid]) ** 2)))
            if valid.any()
            else None
        )
        reg[case] = {}
        for scale, sigma in SCALES.items():
            g = grad(y, sigma)
            for zone, mask in zones.items():
                for idx, source in enumerate(("opt", "sar")):
                    reg[case][scale, zone, source] = region_values(
                        g, anchor_g[scale], refs[scale], mask, idx
                    )
    return scored, reg, y_delta


def reports(work, selected, paper, regional, ydelta):
    from run_e2_aspr_pilot import summarize, METRICS

    pairs = [(BASELINE, k) for k in CASES[1:]] + [
        (CASES[1], CASES[4]),
        (CASES[2], CASES[5]),
        *((CASES[j], CASES[6]) for j in (1, 2, 3, 4, 5, 7)),
    ]
    ids = [r["scene"] for r in selected]
    outputs = {k: [paper[i][k] for i in ids] for k in CASES}
    summary = summarize(
        work, ids, outputs, pairs, diagnostic_fields=(), source_metrics=EXTRA
    )
    write(work / "registry_metrics.json", summary)
    rows(
        work / "gains.csv",
        (
            "scene",
            "stratum",
            "band",
            "case",
            "base_reduction",
            "detail_reduction",
            "shuffle_donor",
            "saved_y_delta_rms",
        ),
        (
            (
                r["scene"],
                r["stratum"],
                r["band"],
                k,
                *r["arms"][k],
                r["donor"] if k == CASES[-1] else "",
                ydelta[r["scene"]][k],
            )
            for r in selected
            for k in CASES
        ),
    )
    groups = {r["scene"]: r["stratum"] for r in selected}
    rows(
        work / "regional_scene.csv",
        (
            "scene",
            "stratum",
            "case",
            "scale",
            "zone",
            "reference",
            "valid_pixels",
            *REG,
        ),
        (
            (i, groups[i], k, *tag, *value)
            for i in ids
            for k in CASES
            for tag, value in regional[i][k].items()
        ),
    )
    guard = []
    for i in ids:
        for k in CASES[1:]:
            for sc, z, s, key, floor in GUARDS:
                ix = REG.index(key) + 1
                oldv, newv = (regional[i][arm][sc, z, s][ix] for arm in (BASELINE, k))
                val = newv - oldv if oldv is not None and newv is not None else None
                guard.append(
                    (
                        i,
                        groups[i],
                        k,
                        sc,
                        z,
                        s,
                        key,
                        floor,
                        val,
                        int(val < -floor) if val is not None else None,
                    )
                )
    rows(
        work / "region_guards.csv",
        (
            "scene",
            "stratum",
            "case",
            "scale",
            "zone",
            "reference",
            "metric",
            "max_allowed_absolute_loss",
            "delta",
            "crossed_loss_limit",
        ),
        guard,
    )

    rows(
        work / "guard_summary.csv",
        ("case", "violating_scenes", "missing_scenes", "complete_pass_scenes"),
        (
            (k, len(bad), len(missing), len(set(ids) - bad - missing))
            for k in CASES[1:]
            for bad, missing in [
                (
                    {x[0] for x in guard if x[2] == k and x[-1] == 1},
                    {x[0] for x in guard if x[2] == k and x[-1] is None},
                )
            ]
        ),
    )
    names = (*METRICS, *EXTRA)
    values = np.asarray(
        [[[*paper[i][k][0], *paper[i][k][1]] for k in CASES] for i in ids], float
    )
    common = np.isfinite(values).all(axis=1)
    facets = defaultdict(list)
    for j, r in enumerate(selected):
        for label in ("all", r["band"], r["stratum"], r["band"] + "/" + r["stratum"]):
            facets[label].append(j)
    results = []
    for label, idx in facets.items():
        for a, b in pairs:
            diff = values[idx, CASES.index(b)] - values[idx, CASES.index(a)]
            for j, key in enumerate(names):
                v = diff[common[idx, j], j]
                sign = -1 if key in ("Nabf", *EXTRA) else 1
                results.append(
                    (
                        label,
                        a,
                        b,
                        key,
                        len(idx),
                        len(v),
                        v.mean() if len(v) else None,
                        np.median(v) if len(v) else None,
                        int((sign * v > 1e-10).sum()),
                        int((sign * v < -1e-10).sum()),
                    )
                )
    rows(
        work / "by_group.csv",
        (
            "group",
            "control",
            "candidate",
            "metric",
            "total",
            "common",
            "mean_delta",
            "median_delta",
            "wins",
            "losses",
        ),
        results,
    )
    screen(work, len(ids))
    return summary


def screen(work, n):
    """Exploratory promotion criteria; no selection on test images."""

    def records(name):
        with (work / name).open(encoding="utf-8-sig") as stream:
            return list(csv.DictReader(stream))

    comparisons = records("paired_comparison.csv")
    joint = "adaptive_joint"
    criteria = []
    for ref in (
        BASELINE,
        "fixed_base",
        "fixed_detail",
        "fixed_joint",
        "shuffled_joint",
    ):
        metrics = {
            r["metric"]: r
            for r in comparisons
            if r["control"] == ref and r["candidate"] == joint
        }
        checks = [("Nabf", "ci_high", 0.0)]
        if ref == BASELINE:
            checks.append(("Nabf", "candidate_minus_control", -0.005))
        for key, col, limit in checks:
            r = metrics[key]
            value = float(r[col]) if r[col] else None
            passed = value is not None and value < limit and int(r["common_count"]) == n
            criteria.append((ref, key, col, "<", limit, value, passed))
        for key, tol in {
            "MI": 0.01,
            "FMI": 0.005,
            "Qabf": 0.0005,
            "VIF": 0.0005,
            "SCD": 0.01,
            "SSIM": 0.001,
            "MS_SSIM": 0.001,
        }.items():
            r = metrics[key]
            value = float(r["ci_low"]) if r["ci_low"] else None
            passed = value is not None and value >= -tol and int(r["common_count"]) == n
            criteria.append((ref, key, "ci_low", ">=", -tol, value, passed))
    guard = next(r for r in records("guard_summary.csv") if r["case"] == joint)
    for field in ("violating_scenes", "missing_scenes"):
        value = int(guard[field])
        criteria.append((BASELINE, "structure", field, "==", 0, value, value == 0))
    rows(
        work / "screen.csv",
        ("control", "metric", "statistic", "op", "threshold", "actual", "pass"),
        criteria,
    )
    verdict = (
        "smoke_only"
        if n != N
        else ("advance" if all(r[-1] for r in criteria) else "review")
    )
    write(
        work / "screen.json",
        dict(
            verdict=verdict,
            failed_checks=sum(not r[-1] for r in criteria),
            note="Exploratory paired intervals, one shuffle, no multiple-testing adjustment.",
        ),
    )
    print("P1 screen:", verdict, flush=True)


def register(work, means, digest):
    group = f"QXS-CDDFUSE-CONDITIONAL-P1-V1-{digest[:12]}"
    custom = work / "selected_split_manifest.json"
    from run_e2_matched_no_pac import register_many

    register_many(
        [
            dict(
                id=f"{group}-{k}",
                comparable_group=group,
                method=f"P1 frozen e16 {k}",
                task="diagnostic",
                status="validation_complete",
                dataset="QXS-SAROPT",
                split="val",
                offset=0,
                sample_count=N,
                split_manifest=custom.as_posix(),
                split_manifest_sha256=sha(custom),
                checkpoint=CKPT.as_posix(),
                checkpoint_sha256=CKPT_SHA,
                result_dir=(work / k).as_posix(),
                raw_metrics=(work / k / "metrics.csv").as_posix(),
                metadata_path=(work / "run_metadata.json").as_posix(),
                metrics=means[k],
                metric_profile="paper",
                output_policy="saved_rgb_uint8_then_y",
                metric_source=dict(
                    type="json_paths",
                    path=(work / "registry_metrics.json").as_posix(),
                    paths={m: [k, m] for m in means[k]},
                ),
            )
            for k in CASES
        ]
    )


def evaluate(work, m, p, digest, workers, smoke):
    import cv2
    import numpy as np
    from PIL import Image
    import torch
    from run_dcfd_frozen import source_pair, quantize, device_identity
    from train_OS import seed_everything
    from test_OS import load_variant_models
    from run_e2_iccr_validation import cuda_device
    from diagnose_lwpd_e2_gate_causality import compose_rgb_y
    from run_e2_aspr_pilot import METRICS
    from io import BytesIO

    if sha(CKPT) != CKPT_SHA:
        raise ValueError("Control e16 checkpoint SHA-256 mismatch")
    with torch.serialization.safe_globals([WindowsPath]):
        state = torch.load(CKPT, map_location="cpu", weights_only=True)
    if (
        state["epoch"] + 1 != 16
        or state["args"]["variant"] != "old_baseline"
        or state["args"]["seed"] != 42
        or Path(state["args"]["split_manifest"]).resolve() != MANIFEST.resolve()
    ):
        raise ValueError("Unexpected original training provenance")
    del state
    seed_everything(42)
    device = cuda_device("cuda")
    with torch.serialization.safe_globals([WindowsPath]):
        models, actual = load_variant_models(CKPT, "cuda", requested="original")
    if actual != "original":
        raise ValueError("Expected original CDDFuse architecture")
    for model in models.values():
        model.eval().requires_grad_(False)
    selected = p["selected"]
    for k in CASES:
        (work / k / "rgb").mkdir(parents=True)
    cache = archive({r["scene"] for r in selected}, METRICS)
    paper, regional, ydelta, pending = {}, {}, {}, {}
    with ThreadPoolExecutor(max_workers=workers, initializer=init_worker) as pool:

        def drain():
            done, _ = wait(tuple(pending), return_when=FIRST_COMPLETED)
            for f in done:
                i = pending.pop(f)
                paper[i], regional[i], ydelta[i] = f.result()
                print(f"Scored {len(paper)}/{len(selected)} | {i}", flush=True)

        for i, r in enumerate(selected):
            scene = r["scene"]
            pair = image_pair(m, scene)
            _, s, col, (opt, sar) = source_pair(pair, device)
            fs = {}
            for k, f in predictions(models, opt, sar, r["arms"], i == 0):
                bgr, expected = compose_rgb_y(quantize(f), col)
                fpath = work / k / "rgb" / f"{scene}.png"
                fp = BytesIO()
                Image.fromarray(bgr[:, :, ::-1]).save(fp, format="PNG")
                data = fp.getvalue()
                # Check the in-memory saved RGB decode and score the identical bytes on disk.
                decoded = cv2.imdecode(
                    np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED
                )
                np.testing.assert_array_equal(
                    cv2.cvtColor(decoded, cv2.COLOR_BGR2YCrCb)[:, :, 0], expected
                )
                atomic_rgb(fpath, data)
                fs[k] = (fpath, hashlib.sha256(expected.tobytes()).hexdigest())
                if k == BASELINE:
                    saved = cv2.imread(
                        str(ARCHIVE / "control_e16" / "rgb" / f"{scene}.png"),
                        cv2.IMREAD_UNCHANGED,
                    )
                    np.testing.assert_array_equal(
                        saved, decoded, err_msg=f"Archived baseline changed: {scene}"
                    )
            pending[pool.submit(score_scene, pair, fs, cache[scene])] = scene
            if len(pending) >= max(2, workers * 2):
                drain()
        while pending:
            drain()
    means = reports(work, selected, paper, regional, ydelta)
    write(
        work / "selected_split_manifest.json",
        dict(
            dataset="QXS-SAROPT",
            optical_dir=m["optical_dir"],
            sar_dir=m["sar_dir"],
            source_manifest=MANIFEST.as_posix(),
            source_manifest_sha256=SPLIT_SHA,
            splits={"train": [], "val": [r["scene"] for r in selected], "test": []},
        ),
    )
    common = read(work / "excluded_scene_ids.json")
    write(
        work / "run_metadata.json",
        dict(
            mode="smoke" if smoke else "conditional_val160",
            checkpoint=CKPT.as_posix(),
            checkpoint_sha256=CKPT_SHA,
            epoch=16,
            seed=42,
            split="val",
            split_parent=MANIFEST.as_posix(),
            split_parent_sha256=SPLIT_SHA,
            plan_sha256=digest,
            selected=selected,
            device=device_identity(device),
            sample_count=len(selected),
            common_finite_counts={
                k: len(selected) - len(bad) for k, bad in common.items()
            },
            metric_profile="paper",
            output_policy="saved_rgb_uint8_then_y",
            guards=GUARDS,
            archive=ARCHIVE.as_posix(),
            archive_hashes={
                f: sha(ARCHIVE / "control_e16" / f)
                for f in ("metrics.csv", "diagnostics.csv")
            },
            source_hashes=p["code"],
            cuts=p["cuts"],
            p0_sha256=P0_SHA,
            selection_seed=SEED,
            region_scales=SCALES,
        ),
    )
    return means


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", choices=("plan", "evaluate", "smoke", "all", "register")
    )
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--metric-profile", choices=("paper",), default="paper")
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=4)
    args = parser.parse_args()

    if args.mode == "smoke":
        m, plan = build_plan(True)
        tmp = ROOT / ("smoke_" + uuid4().hex[:12])
        means = evaluate(tmp, m, plan, None, 1, True)
        print(
            "Smoke OK 4666, no registration",
            tmp,
            {k: round(v["Nabf"], 6) for k, v in means.items()},
        )
        return
    if args.mode == "plan" or (args.mode == "all" and not PLAN.exists()):
        m, plan, digest = make_plan()
        if args.mode == "plan":
            return
    else:
        m, plan, digest = checked_plan()
    output = ROOT / f"eval_{digest[:12]}"
    if args.mode == "register":
        if read(output / "run_metadata.json")["plan_sha256"] != digest:
            raise ValueError("Output/plan mismatch")
        means = read(output / "registry_metrics.json")
    else:
        work = stage_dir(output)
        means = evaluate(work, m, plan, digest, args.workers, False)
        work.rename(output)
    print("Results:", output, flush=True)
    register(output, means, digest)


if __name__ == "__main__":
    main()
