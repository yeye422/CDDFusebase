"""E4 to E5 only. Four supervised training arms, no inference corrections."""

import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch
from itertools import combinations
import numpy as np
import torch
import run_cddfuse_factor_p4d as d
from run_cddfuse_factor_p4d import (
    p,
    probe,
    TERMS,
    FP32Losses,
    sha,
    read,
    write,
    rows,
    METRICS,
    summarize,
    device_identity,
    cuda_device,
    register_many,
    score_arm,
    ckpt,
)

PARENT = "6d4b0bd1e159933eab72fb6c043420130e5be08232bc9661283842637814c2e7"
OLD_MODEL = d.ROOT / PARENT[:12]
OLD_OUT = d.OUT / PARENT[:12]
ROOT = Path("models/cddfuse_ratio_p4d2_v1")
OUT = Path("test_result/cddfuse_ratio_p4d2_v1")
ARMS = {"R0": "original", "R1": "", "R3": "DP", "R5": "ODP"}
REUSE = ("D0", "D6", "D7")
ALPHA = 0.75
O_FACTOR = 0.25


def compute_loss(opt, sar, y, mask, losses, arm):
    """Detach only the weights. Backpropagate the scalar loss via the original output."""
    if opt.shape[0] != 1 or arm not in ARMS:
        raise ValueError("Expected one image and a valid arm")
    if arm == "R0":
        # Original loss, including its exact backward graph. No dynamic rescaling.
        total, i, g = FP32Losses.fusion_old(losses, opt, sar, y, mask, 10.0)
        norm = probe.rms(torch.autograd.grad(total, y, retain_graph=True)[0].float())
        return (
            total,
            dict(intensity=i, gradient=g),
            dict(ref_rms=norm, balanced_rms=norm, legacy_loss=total.detach()),
        )
    with torch.autocast("cuda", enabled=False):
        opt, sar, y = opt.float(), sar.float(), y.float()
        if not torch.equal(sar > 0, mask > 0.5):
            raise ValueError("Unexpected SAR mask")

        # Source-only masks, after augmentation. Identical to P3/P4.
        def u8(x):
            return (x.detach()[0, 0] * 255).round().byte().cpu().numpy()

        valid, zones, _, _ = p.evidence(u8(opt), u8(sar))
        masks = {
            k: torch.as_tensor(v, device=y.device)[None, None]
            for k, v in dict(valid=valid, **zones).items()
        }
        t = probe.targets(opt, sar, losses, masks)
        terms = probe.components(y, t, losses.sobel)
        keys = ["intensity", "gradient", *(TERMS[k] for k in ARMS[arm])]
        vectors = {
            k: torch.autograd.grad(terms[k], y, retain_graph=True, create_graph=False)[
                0
            ].detach()
            for k in keys
        }
        i = vectors["intensity"]
        g = 10 * vectors["gradient"]
        ref = probe.rms(i + g)
        struct = 10 * terms["gradient"]
        s = g
        diagnostics = {}
        for k in ARMS[arm]:
            key = TERMS[k]
            mult = (
                0.35 * ref / probe.rms(vectors[key]).clamp_min(probe.EPS)
            ).clamp_max(50)
            if k == "O":
                mult = mult * O_FACTOR
            struct = struct + mult * terms[key]
            s = s + mult * vectors[key]
            diagnostics["weight_" + k] = mult
        ri, rs = [probe.rms(z).clamp_min(probe.EPS) for z in (i, s)]
        mixed = (1 - ALPHA) * i / ri + ALPHA * s / rs
        # Match the unmodified fusion gradient before adding the unchanged decomposition term.
        scale = ref / probe.rms(mixed).clamp_min(probe.EPS)
        wi, ws = (1 - ALPHA) * scale / ri, ALPHA * scale / rs
        loss = wi * terms["intensity"] + ws * struct
        diagnostics.update(
            weight_I=wi,
            weight_S=ws,
            ref_rms=ref,
            balanced_rms=probe.rms(wi * i + ws * s),
            legacy_loss=terms["intensity"].detach() + 10 * terms["gradient"].detach(),
            **{k: terms[k].detach() for k in TERMS.values()},
        )
        return loss, terms, diagnostics


class AblationLoss(FP32Losses):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.stats = {}
        self.count = 0

    def fusion_old(self, optical, sar, generated, sar_valid, stage2_gradient_weight):
        if stage2_gradient_weight != 10 or not torch.is_grad_enabled():
            raise ValueError(
                "P4-D2 requires the original training path with gradients enabled"
            )
        loss, terms, diag = compute_loss(
            optical, sar, generated, sar_valid, self, self.arm
        )
        for k, v in diag.items():
            self.stats[k] = self.stats.get(k, 0) + v.detach()
        self.count += 1
        return loss, terms["intensity"], terms["gradient"]


def protocol():
    args, splits, m, parent, token = d.protocol()
    if token != PARENT or read(OLD_MODEL / "protocol.json") != parent:
        raise ValueError("P4-D recipe or source fingerprint changed")
    archive = {}
    for cohort, ids in parent["cohorts"].items():
        folder = OLD_OUT / f"e5_{cohort}"
        meta = read(folder / "run_metadata.json")
        if (
            meta["protocol"] != PARENT
            or meta["epoch"] != 5
            or meta["metric_profile"] != "paper"
            or meta["output_policy"] != "saved_rgb_uint8_then_y"
            or read(folder / "selected_split_manifest.json")["splits"]["val"] != ids
        ):
            raise ValueError("Wrong historical comparison group")
        for k in REUSE:
            raw = OLD_OUT / "direct_rgb" / folder.name / k / "raw.json"
            h = sha(ckpt(OLD_MODEL, k, 5))
            if meta["checkpoint_hashes"][k] != h:
                raise ValueError("Historical checkpoint changed")
            unpack(read(raw), ids, h)
            archive[f"{cohort}_{k}"] = sha(raw)
    spec = dict(
        parent,
        source_p4d=PARENT,
        code=sha(__file__),
        arms=ARMS,
        alpha=ALPHA,
        over_multiplier_after_cap=O_FACTOR,
        archive=archive,
        epoch=5,
        note="Matched original loss R0 and three train-only variants. Direct RGB inference.",
    )
    digest = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    return args, splits, m, spec, digest


def unpack(raw, ids, checkpoint):
    if raw["ids"] != ids or raw["checkpoint"] != checkpoint:
        raise ValueError("Evaluation archive mismatch")
    out = []
    for i in ids:
        vals = [float(v) if v is not None else np.nan for v in raw["scores"][i]]
        if len(vals) != len(METRICS) + len(p.EXTRA):
            raise ValueError("Wrong metric columns")
        out.append((vals[: len(METRICS)], vals[len(METRICS) :], ()))
    return out


def report(work, ids, outputs):
    x = {k: np.array([row[0] for row in v]) for k, v in outputs.items()}
    common = np.isfinite(np.stack(list(x.values()))).all(0)
    core = [METRICS.index(h) for h in ("MI", "Qabf", "Nabf", "VIF")]
    bands = np.array([int(i) < 12000 for i in ids])
    overview = []
    for a, b in comparisons():
        delta = x[b] - x[a]
        for label, band in [
            ("all", np.ones(len(ids), bool)),
            ("lt12000", bands),
            ("ge12000", ~bands),
        ]:
            keep = band & common[:, core].all(1)
            wins = (delta[keep][:, core] * [1, 1, -1, 1] > 0).all(1)
            overview.append(
                (
                    label,
                    a,
                    b,
                    int(keep.sum()),
                    int(wins.sum()),
                    *(
                        delta[band & ok, j].mean() if (band & ok).any() else None
                        for j, ok in enumerate(common.T)
                    ),
                )
            )
    rows(
        work / "overview.csv",
        (
            "band",
            "reference",
            "candidate",
            "joint_n",
            "joint_wins",
            *("delta_" + h for h in METRICS),
        ),
        overview,
    )


def comparisons():
    return (
        list(combinations(ARMS, 2))
        + [("R0", k) for k in REUSE]
        + [(k, b) for k in REUSE for b in ("R1", "R3", "R5")]
    )


def validation(root, dest, epoch, cohort, m, spec, digest, workers, device):
    ids = spec["cohorts"][cohort]
    output = dest / f"e{epoch}_{cohort}"
    paths = {k: ckpt(root, k, epoch) for k in ARMS}
    paths.update({k: ckpt(OLD_MODEL, k, 5) for k in REUSE})
    hashes = {k: sha(path) for k, path in paths.items()}

    if not output.exists():
        outputs = {}
        for k, path in paths.items():
            folder = (OLD_OUT if k in REUSE else dest) / "direct_rgb" / output.name / k
            if (
                k in REUSE
                and sha(folder / "raw.json") != spec["archive"][f"{cohort}_{k}"]
            ):
                raise ValueError("Changed P4-D raw scores")
            if k in ARMS and not folder.exists():
                print("Direct evaluation", epoch, cohort, k, flush=True)
                score_arm(folder, path, ids, m, workers, device)
            outputs[k] = unpack(read(folder / "raw.json"), ids, hashes[k])
        stage = p.stage_dir(output)
        for k in paths:
            (stage / k).mkdir()
        pairs = comparisons()
        means = summarize(
            stage, ids, outputs, pairs, diagnostic_fields=(), source_metrics=p.EXTRA
        )
        report(stage, ids, outputs)
        write(stage / "registry_metrics.json", means)
        write(
            stage / "selected_split_manifest.json",
            dict(
                dataset="QXS-SAROPT",
                optical_dir=m["optical_dir"],
                sar_dir=m["sar_dir"],
                source_manifest_sha256=p.SPLIT_SHA,
                splits=dict(train=[], val=ids, test=[]),
            ),
        )
        write(
            stage / "run_metadata.json",
            dict(
                protocol=digest,
                checkpoint_hashes=hashes,
                epoch=epoch,
                cohort=cohort,
                metric_profile="paper",
                output_policy="saved_rgb_uint8_then_y",
                device=device_identity(device),
                rgb_root=(dest / "direct_rgb" / output.name).as_posix(),
                historical_reference=(OLD_OUT / "direct_rgb" / output.name).as_posix(),
                reused=REUSE,
                common_counts={
                    k: len(ids) - len(v)
                    for k, v in read(stage / "excluded_scene_ids.json").items()
                },
            ),
        )
        stage.rename(output)
    meta = read(output / "run_metadata.json")
    if meta["protocol"] != digest or meta["checkpoint_hashes"] != hashes:
        raise ValueError("Wrong result protocol")
    means = read(output / "registry_metrics.json")
    custom = output / "selected_split_manifest.json"
    group = f"QXS-P4D2-{digest[:12]}-E{epoch}-{cohort.upper()}"
    return [
        dict(
            id=group + "-" + k,
            comparable_group=group,
            method="P4D2 direct " + k,
            task="diagnostic",
            status="validation_complete",
            dataset="QXS-SAROPT",
            split="val",
            offset=0,
            sample_count=len(ids),
            split_manifest=custom.as_posix(),
            split_manifest_sha256=sha(custom),
            checkpoint=paths[k].as_posix(),
            checkpoint_sha256=hashes[k],
            result_dir=(output / k).as_posix(),
            raw_metrics=(output / k / "metrics.csv").as_posix(),
            metadata_path=(output / "run_metadata.json").as_posix(),
            metrics=means[k],
            metric_profile="paper",
            output_policy="saved_rgb_uint8_then_y",
            metric_source=dict(
                type="json_paths",
                path=(output / "registry_metrics.json").as_posix(),
                paths={h: [k, h] for h in means[k]},
            ),
        )
        for k in paths
    ]


def smoke(m, args, device):
    from test_OS import forward_variant
    from diagnose_lwpd_e2_gate_causality import compose_rgb_y
    from utils.Evaluator import PaperEvaluator

    d.train.seed_everything(d.SEED)
    models = d.train.build_models(device, "old_baseline")
    pair = p.image_pair(m, "4666")
    _, sar, col, (o, s) = d.source_pair(pair, device)
    opts = d.train.make_optimizers(models, args)
    sched = d.train.make_schedulers(opts, args)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024.0)
    _, gen = d.make_loader([pair], args)
    d.restore_training(models, opts, sched, scaler, gen, ROOT, "R0", 4, "smoke")

    def direct():
        with torch.no_grad():
            y = forward_variant(models, "original", o, s)[0]
            return compose_rgb_y(d.quantize(y), col)[1]

    before = direct()
    for k in ARMS:
        loss = AblationLoss(k).to(device)
        for model in models.values():
            model.zero_grad(set_to_none=True)
        with patch.object(d.train, "cc", d.fp32_cc), torch.autocast(
            "cuda", dtype=torch.float16
        ):
            total, _ = d.train.forward_loss(
                models, loss, o, s, (s > 0).float(), 2, args
            )
        total.backward()
        if loss.count != 1 or not torch.isfinite(total):
            raise ValueError(k)
        for model in models.values():
            grads = [v.grad for v in model.parameters() if v.grad is not None]
            if not grads or not all(torch.isfinite(g).all() for g in grads):
                raise ValueError("Invalid gradient")
        torch.testing.assert_close(
            loss.stats["ref_rms"], loss.stats["balanced_rms"], rtol=1e-5, atol=1e-9
        )
        print(k, "backward OK", float(total.detach()))
    np.testing.assert_array_equal(before, direct())
    assert len(PaperEvaluator.metric_vector(before, col[:, :, 0], sar)) == 14
    print("Smoke OK, no optimizer updates or registration")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", choices=("preflight", "smoke", "pilot", "train", "evaluate")
    )
    parser.add_argument("--arm", choices=tuple(ARMS))
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=4)
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--metric-profile", choices=("paper",), default="paper")
    cli = parser.parse_args()
    if cli.arm and cli.mode != "train":
        parser.error("--arm only applies to train")
    args, splits, m, spec, digest = protocol()
    device = cuda_device(cli.device)
    root, dest = ROOT / digest[:12], OUT / digest[:12]
    print("CUDA ready | E4 -> E5 |", list(ARMS), "|", root, dest, flush=True)
    if cli.mode == "preflight":
        return
    # Keep the historical P4-D module and its archive fingerprint intact on disk.
    with patch.multiple(d, ARMS=ARMS, AblationLoss=AblationLoss):
        if cli.mode == "smoke":
            smoke(m, args, device)
            return
        if cli.mode != "evaluate":
            root.mkdir(parents=True, exist_ok=True)
            lock = root / "protocol.json"
            if not lock.exists():
                write(lock, spec)
            if read(lock) != spec:
                raise ValueError("Changed recipe")
            for k in [cli.arm] if cli.arm else ARMS:
                d.train_branch(root, k, 5, args, splits["train"], device, digest)
                entry = d.training_entry(root, k, 5, digest)
                for field in ("id", "comparable_group", "method"):
                    entry[field] = entry[field].replace("P4D", "P4D2")
                d.full.register_many_safely([entry])
    if cli.mode == "train":
        return
    for k in ARMS:
        if not ckpt(root, k, 5).exists():
            raise ValueError(f"Missing {k} E5, run pilot first")
        d.training_entry(root, k, 5, digest)
    entries = []
    for cohort in ("dev", "confirm"):
        entries.extend(
            validation(root, dest, 5, cohort, m, spec, digest, cli.workers, device)
        )
    register_many(entries)
    print("Completed:", dest, flush=True)


if __name__ == "__main__":
    main()
