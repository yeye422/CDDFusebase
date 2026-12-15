"""Train-only 2^3 factorial ablation. All inference uses unmodified original CDDFuse."""

import argparse
import hashlib
import json
import random
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from itertools import combinations
from pathlib import Path, WindowsPath
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import torch
from torch.utils.data import DataLoader

import train_OS as train
import run_cddfuse_control_fullimage_amp as control
import run_cddfuse_reach_p3 as probe
from cddfuse_lwpd_amp import FP32Losses, fp32_cc
from run_cddfuse_conditional_p1 import read, write, sha, rows
from run_dcfd_frozen import source_pair, quantize, device_identity
from run_e2_aspr_pilot import summarize, METRICS
from run_e2_iccr_validation import cuda_device
from run_e2_matched_no_pac import register_many
from utils.dataset_os import manifest_pairs, validate_manifest_splits

p = probe.p
full = control.full
ARMS = dict(
    zip([f"D{j}" for j in range(8)], ["", "O", "D", "P", "OD", "OP", "DP", "ODP"])
)
TERMS = dict(O="over", D="direction", P="keep")
REFERENCE = "original_e16"
ROOT = Path("models/cddfuse_factor_p4d_v1")
OUT = Path("test_result/cddfuse_factor_p4d_v1")
P4C = Path("test_result/cddfuse_state_p4c_v1/9f19fe423a5e")
PHASE1 = 4
E4 = control.MODEL_ROOT / "seed42" / "epoch_004.pth"
E4_SHA = "1119bd5ad24478262588a6fff07b52f8402316b2928bc9aad32ebbf552875f2a"
SEED = 42


def compute_loss(opt, sar, y, mask, losses, arm):
    """Detach only the weights. Backpropagate the scalar loss via the original output."""
    if opt.shape[0] != 1 or arm not in ARMS:
        raise ValueError("Expected one image and a valid arm")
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
            struct = struct + mult * terms[key]
            s = s + mult * vectors[key]
            diagnostics["weight_" + k] = mult
        ri, rs = [probe.rms(z).clamp_min(probe.EPS) for z in (i, s)]
        mixed = 0.5 * i / ri + 0.5 * s / rs
        # Match the unmodified fusion gradient before adding the unchanged decomposition term.
        scale = ref / probe.rms(mixed).clamp_min(probe.EPS)
        wi, ws = 0.5 * scale / ri, 0.5 * scale / rs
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
                "P4-D requires the original training path with gradients enabled"
            )
        loss, terms, diag = compute_loss(
            optical, sar, generated, sar_valid, self, self.arm
        )
        for k, v in diag.items():
            self.stats[k] = self.stats.get(k, 0) + v.detach()
        self.count += 1
        return loss, terms["intensity"], terms["gradient"]


def protocol():
    args = control.control_args()
    if (
        args.init_checkpoint.lower() != "none"
        or args.resume
        or args.variant != "old_baseline"
        or args.training_policy != "all"
        or args.phase1_epochs != 4
        or args.epochs != 16
        or args.seed != 42
        or args.batch_size != 1
        or args.accumulation_steps != 8
        or not args.amp
        or args.num_workers
        or args.decomp_weight != 2
        or args.stage2_gradient_weight != 10
        or args.max_train_batches
        or args.train_limit
        or args.patch_size != 256
        or args.invalid_threshold != 0
    ):
        raise ValueError("Unexpected training recipe")
    if sha(p.MANIFEST) != p.SPLIT_SHA:
        raise ValueError("Unexpected data manifest")
    phase1_state()
    args.init_checkpoint = E4.as_posix()
    args.p4d_init_sha256 = E4_SHA
    splits, m = manifest_pairs(p.DATA, p.MANIFEST)
    validate_manifest_splits(m)
    if len(splits["train"]) != 8000:
        raise ValueError("Expected train8000")
    cohorts = read(P4C / "protocol.json")
    ids = {k: cohorts[k] for k in ("dev", "confirm")}
    valid = set(map(str, m["splits"]["val"]))
    if any(
        len(v) != 160 or len(set(v)) != 160 or not set(v) <= valid for v in ids.values()
    ) or set(ids["dev"]) & set(ids["confirm"]):
        raise ValueError("Invalid val cohorts")
    for k, v in ids.items():
        if v != read(P4C / k / "selected_split_manifest.json")["splits"]["val"]:
            raise ValueError("P4-C cohort drift")
    files = [
        __file__,
        train.__file__,
        control.__file__,
        full.__file__,
        probe.__file__,
        p.__file__,
        "cddfuse_lwpd_amp.py",
        "utils/dataset_os.py",
        "net.py",
        "test_OS.py",
        "utils/Evaluator.py",
        "utils/loss.py",
        "run_e2_aspr_pilot.py",
        "diagnose_lwpd_e2_gate_causality.py",
    ]
    spec = dict(
        arms=ARMS,
        seed=SEED,
        cohorts=ids,
        manifest=p.SPLIT_SHA,
        source={Path(f).name: sha(f) for f in files},
        training=json.loads(json.dumps(vars(args), default=str)),
        torch=str(torch.__version__),
        phase1=dict(path=E4.as_posix(), sha256=E4_SHA, epoch=PHASE1, phase2_seed=SEED),
        note="Inherit historical E4 and optimizer state. Restart all RNG streams for E5. Direct RGB inference.",
    )
    digest = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    return args, splits, m, spec, digest


def ckpt(root, arm, epoch):
    return root / arm / f"epoch_{epoch:03d}.pth"


def load_state(path):
    with torch.serialization.safe_globals([WindowsPath]):
        return torch.load(path, map_location="cpu", weights_only=True)


def phase1_state():
    if sha(E4) != E4_SHA:
        raise ValueError("Original Phase I checkpoint SHA-256 mismatch")
    state = load_state(E4)
    args = state["args"]
    if (
        state["epoch"] + 1 != PHASE1
        or args["variant"] != "old_baseline"
        or args["phase1_epochs"] != PHASE1
        or args["seed"] != SEED
        or Path(args["split_manifest"]).resolve() != p.MANIFEST.resolve()
        or not state["scaler"]
        or not state["optimizers"]
        or not state["schedulers"]
    ):
        raise ValueError("Expected original train8000 seed42 Phase I E4")
    return state


def restore_training(models, opts, sched, scaler, gen, root, arm, last, digest):
    if arm not in ARMS or last < PHASE1:
        raise ValueError("P4-D only supports Phase II")
    if last == PHASE1:
        state = phase1_state()
        train.seed_everything(SEED)
        gen.manual_seed(SEED)
        history = []
        print(
            f"{arm}: inheriting {E4}, starting Phase II at E5 (seed {SEED})", flush=True
        )
    else:
        state = load_state(ckpt(root, arm, last))
        if (
            state["epoch"] + 1 != last
            or state["args"]["p4d_protocol"] != digest
            or state["args"]["p4d_arm"] != arm
            or state["args"]["p4d_init_sha256"] != E4_SHA
        ):
            raise ValueError("Wrong resume point")
        restore(state["rng"], gen)
        history = state["history"]
    train.load_model_weights(models, state)
    for k in opts:
        opts[k].load_state_dict(state["optimizers"][k])
        sched[k].load_state_dict(state["schedulers"][k])
    scaler.load_state_dict(state["scaler"])
    return history


def snapshot(path, state):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    stage = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    torch.save(state, stage)
    stage.rename(path)


def capture(gen):
    alg, arr, pos, has_gauss, cached = np.random.get_state()
    return dict(
        cpu=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state(),
        python=random.getstate(),
        numpy=(alg, arr.tolist(), pos, has_gauss, cached),
        loader=gen.get_state(),
    )


def restore(rng, gen):
    torch.set_rng_state(rng["cpu"])
    torch.cuda.set_rng_state(rng["cuda"])
    random.setstate(rng["python"])
    alg, arr, *tail = rng["numpy"]
    np.random.set_state((alg, np.asarray(arr, dtype=np.uint32), *tail))
    gen.set_state(rng["loader"])


def make_loader(pairs, args):
    dataset = full.FullImageDataset(
        pairs,
        patch_size=args.patch_size,
        training=True,
        invalid_threshold=args.invalid_threshold,
        min_valid_fraction=args.min_valid_fraction,
    )
    gen = torch.Generator().manual_seed(SEED)
    return (
        DataLoader(
            dataset,
            batch_size=1,
            shuffle=True,
            pin_memory=True,
            num_workers=0,
            generator=gen,
        ),
        gen,
    )


def train_branch(root, arm, end, args, pairs, device, digest):
    from copy import copy

    args = copy(args)
    args.output_dir = root
    args.run_name = arm
    args.p4d_arm = arm
    args.p4d_protocol = digest
    phase = 2
    start = PHASE1
    last = max(
        [start] + [e for e in range(start + 1, end + 1) if ckpt(root, arm, e).exists()]
    )
    if last == end:
        return
    train.seed_everything(SEED)
    loader, gen = make_loader(pairs, args)
    models = train.build_models(device, args.variant)
    train.configure_trainability(models, args.training_policy)
    opts = train.make_optimizers(models, args)
    sched = train.make_schedulers(opts, args)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024.0)
    history = restore_training(
        models, opts, sched, scaler, gen, root, arm, last, digest
    )
    for e in range(last + 1, end + 1):
        loss = AblationLoss(arm).to(device)
        print(f"{arm} epoch {e}/{end} phase {phase}", flush=True)
        with patch.object(train, "cc", fp32_cc):
            stats = full.full_image_epoch(
                models, loss, loader, device, phase, args, opts, scaler
            )
        stats["skipped_windows"] = (
            len(loader) // args.accumulation_steps - stats["optimizer_steps"]
        )
        if phase == 2:
            if loss.count != len(loader):
                raise ValueError("Incomplete loss evaluation")
            stats.update({k: float(v / loss.count) for k, v in loss.stats.items()})
        if not stats["optimizer_steps"] or not np.isfinite(list(stats.values())).all():
            raise ValueError("Invalid training epoch")
        for k in train.active_names(models, phase):
            sched[k].step()
            for group in opts[k].param_groups:
                group["lr"] = max(group["lr"], args.min_lr)
        history.append(
            dict(epoch=e, phase=phase, **{k: float(v) for k, v in stats.items()})
        )
        snapshot(
            ckpt(root, arm, e),
            dict(
                epoch=e - 1,
                args=vars(args),
                history=history,
                rng=capture(gen),
                CDDF_Encoder=models["encoder"].state_dict(),
                CDDF_Decoder=models["decoder"].state_dict(),
                BaseFuseLayer=models["base_fuse"].state_dict(),
                DetailFuseLayer=models["detail_fuse"].state_dict(),
                optimizers={k: v.state_dict() for k, v in opts.items()},
                schedulers={k: v.state_dict() for k, v in sched.items()},
                scaler=scaler.state_dict(),
            ),
        )


def training_entry(root, arm, epoch, digest):
    path = ckpt(root, arm, epoch)
    state = load_state(path)
    if (
        state["epoch"] + 1 != epoch
        or state["args"]["p4d_protocol"] != digest
        or state["args"]["p4d_arm"] != arm
    ):
        raise ValueError("Training archive mismatch")
    history = path.parent / f"history_e{epoch}.json"
    if not history.exists():
        write(history, state["history"])
    if read(history) != state["history"]:
        raise ValueError("History mismatch")
    group = f"QXS-P4D-{digest[:12]}-TRAIN-E{epoch}"
    return dict(
        id=group + "-" + arm,
        comparable_group=group,
        task="training",
        status="training_complete",
        dataset="QXS-SAROPT",
        split="train",
        offset=0,
        sample_count=8000,
        method="P4D " + arm,
        checkpoint=path.as_posix(),
        checkpoint_sha256=sha(path),
        split_manifest=p.MANIFEST.as_posix(),
        split_manifest_sha256=p.SPLIT_SHA,
        result_dir=path.parent.as_posix(),
        metadata_path=(root / "protocol.json").as_posix(),
        raw_metrics=history.as_posix(),
        metrics={},
    )


def score_arm(output, model_path, ids, m, workers, device):
    from test_OS import forward_variant
    from diagnose_lwpd_e2_gate_causality import compose_rgb_y
    import cv2

    state = load_state(model_path)
    models = train.build_models(device, "old_baseline")
    train.load_model_weights(models, state)
    for model in models.values():
        model.eval().requires_grad_(False)
    stage = p.stage_dir(output)
    (stage / "rgb").mkdir()
    pending, scored = {}, {}

    def drain():
        for task in wait(pending, return_when=FIRST_COMPLETED).done:
            i = pending.pop(task)
            v, extra, _ = task.result()
            scored[i] = [float(t) if np.isfinite(t) else None for t in (*v, *extra)]

    with torch.inference_mode(), ThreadPoolExecutor(
        max_workers=workers, initializer=p.init_worker
    ) as pool:
        for i in ids:
            pair = p.image_pair(m, i)
            _, _, col, (opt, sar) = source_pair(pair, device)
            y = forward_variant(models, "original", opt, sar)[0]
            bgr, expected = compose_rgb_y(quantize(y), col)
            ok, encoded = cv2.imencode(".png", bgr)
            if not ok:
                raise ValueError("Encoding failed")
            f = stage / "rgb" / f"{i}.png"
            p.atomic_rgb(f, encoded.tobytes())
            pending[
                pool.submit(
                    p.score_one, f, pair, hashlib.sha256(expected.tobytes()).hexdigest()
                )
            ] = i
            if len(pending) >= workers * 2:
                drain()
        while pending:
            drain()
    write(stage / "raw.json", dict(checkpoint=sha(model_path), ids=ids, scores=scored))
    stage.rename(output)


def effects(values):
    """High-minus-low effects, including factorial interactions, one value per scene."""
    for size in (1, 2, 3):
        for subset in combinations(TERMS, size):
            signs = np.array(
                [
                    np.prod([1 if k in active else -1 for k in subset])
                    for active in ARMS.values()
                ]
            )
            yield "".join(subset), np.einsum("a,anm->nm", signs, values) / 4


def factor_report(work, ids, outputs):
    x = np.array([[v[0] for v in group] for group in outputs.values()], float)
    common = np.isfinite(x).all(0)
    rng = np.random.default_rng(20261222)
    bands = np.array([int(i) < 12000 for i in ids])
    stats = []
    for term, delta in effects(x[:8]):
        for label, mask in [
            ("all", np.ones(len(ids), bool)),
            ("lt12000", bands),
            ("ge12000", ~bands),
        ]:
            for j, key in enumerate(METRICS):
                v = delta[mask & common[:, j], j]
                n = len(v)
                ci = (
                    np.quantile(
                        v[rng.integers(n, size=(2000, n))].mean(1), [0.025, 0.975]
                    )
                    if n > 1
                    else (None, None)
                )
                stats.append(
                    (
                        label,
                        term,
                        key,
                        n,
                        v.mean() if n else None,
                        *ci,
                        int((v * (-1 if key == "Nabf" else 1) > 0).sum()),
                    )
                )
    rows(
        work / "factor_effects.csv",
        (
            "band",
            "effect",
            "metric",
            "n",
            "mean",
            "ci_low",
            "ci_high",
            "favorable_scenes",
        ),
        stats,
    )
    overview = []
    for ref in ["D0", REFERENCE] if REFERENCE in outputs else ["D0"]:
        for j, k in enumerate(ARMS):
            if k == ref:
                continue
            delta = x[j] - x[list(outputs).index(ref)]
            core = [METRICS.index(h) for h in ("MI", "Qabf", "Nabf", "VIF")]
            keep = common[:, core].all(1)
            wins = (delta[keep][:, core] * [1, 1, -1, 1] > 0).all(1)
            overview.append(
                (
                    ref,
                    k,
                    ARMS[k],
                    keep.sum(),
                    wins.sum(),
                    *(
                        (
                            delta[common[:, col], col].mean()
                            if common[:, col].any()
                            else None
                        )
                        for col in range(len(METRICS))
                    ),
                )
            )
    rows(
        work / "overview.csv",
        (
            "reference",
            "arm",
            "terms",
            "joint_n",
            "joint_wins",
            *("delta_" + k for k in METRICS),
        ),
        overview,
    )


def validation(root, dest, epoch, cohort, m, spec, digest, workers, device):
    ids = spec["cohorts"][cohort]
    output = dest / f"e{epoch}_{cohort}"
    paths = {k: ckpt(root, k, epoch) for k in ARMS}
    if epoch == 16:
        paths[REFERENCE] = p.CKPT
    hashes = {k: sha(path) for k, path in paths.items()}
    if epoch == 16 and hashes[REFERENCE] != p.CKPT_SHA:
        raise ValueError("Changed historical baseline")
    if not output.exists():
        outputs = {}
        for k, path in paths.items():
            if k == REFERENCE:
                archived = p.archive(set(ids), METRICS)
                outputs[k] = [archived[i] for i in ids]
                continue
            folder = dest / "direct_rgb" / f"e{epoch}_{cohort}" / k
            if not folder.exists():
                print("Direct evaluation", epoch, cohort, k, flush=True)
                score_arm(folder, path, ids, m, workers, device)
            raw = read(folder / "raw.json")
            if raw["ids"] != ids or raw["checkpoint"] != hashes[k]:
                raise ValueError("Evaluation archive mismatch")
            outputs[k] = []
            for i in ids:
                vals = [float(v) if v is not None else np.nan for v in raw["scores"][i]]
                outputs[k].append((vals[: len(METRICS)], vals[len(METRICS) :], ()))
        stage = p.stage_dir(output)
        for k in paths:
            (stage / k).mkdir()
        pairs = list(combinations(ARMS, 2))
        if epoch == 16:
            pairs.extend((REFERENCE, k) for k in ARMS)
        means = summarize(
            stage, ids, outputs, pairs, diagnostic_fields=(), source_metrics=p.EXTRA
        )
        factor_report(stage, ids, outputs)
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
                historical_reference=p.ARCHIVE.as_posix() if epoch == 16 else None,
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
    group = f"QXS-P4D-{digest[:12]}-E{epoch}-{cohort.upper()}"
    return [
        dict(
            id=group + "-" + k,
            comparable_group=group,
            method="P4D direct " + k,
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
    # One known validation pair, historical Phase I initialization, no optimizer step.
    from test_OS import forward_variant

    train.seed_everything(SEED)
    models = train.build_models(device, "old_baseline")
    pair = p.image_pair(m, "4666")
    _, _, col, (o, s) = source_pair(pair, device)
    opt = train.make_optimizers(models, args)
    _, gen = make_loader([pair], args)
    work = p.stage_dir(OUT / ("smoke_" + uuid4().hex[:12]))
    sched = train.make_schedulers(opt, args)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024.0)
    restore_training(models, opt, sched, scaler, gen, work, "D0", PHASE1, "smoke")
    if (
        not opt["encoder"].state
        or sched["encoder"].last_epoch != PHASE1
        or scaler.get_scale() != 4096.0
    ):
        raise ValueError("E4 state was not restored")
    tmp = work / "check.pth"
    train.configure_trainability(models, "all")
    snapshot(
        tmp,
        dict(
            epoch=PHASE1 - 1,
            args=vars(args),
            rng=capture(gen),
            history=[],
            CDDF_Encoder=models["encoder"].state_dict(),
            CDDF_Decoder=models["decoder"].state_dict(),
            BaseFuseLayer=models["base_fuse"].state_dict(),
            DetailFuseLayer=models["detail_fuse"].state_dict(),
            optimizers={k: v.state_dict() for k, v in opt.items()},
            schedulers={k: v.state_dict() for k, v in sched.items()},
            scaler=scaler.state_dict(),
        ),
    )
    saved = load_state(tmp)

    def draws():
        return (
            random.random(),
            float(np.random.rand()),
            float(torch.rand(1)),
            float(torch.rand(1, device=device)),
            torch.randperm(8, generator=gen).tolist(),
        )

    expected = draws()
    restore(saved["rng"], gen)
    if draws() != expected:
        raise ValueError("RNG restore mismatch")
    train.load_model_weights(models, saved)
    with torch.no_grad():
        anchor = forward_variant(models, "original", o, s)[0].clone()
    for k in ARMS:
        loss = AblationLoss(k).to(device)
        for model in models.values():
            model.zero_grad(set_to_none=True)
        with patch.object(train, "cc", fp32_cc), torch.autocast(
            "cuda", dtype=torch.float16
        ):
            total, _ = train.forward_loss(models, loss, o, s, (s > 0).float(), 2, args)
        total.backward()
        if loss.count != 1 or not torch.isfinite(total):
            raise ValueError("Training path not reached")
        for model in models.values():
            grads = [v.grad for v in model.parameters() if v.grad is not None]
            if not grads or not all(torch.isfinite(g).all() for g in grads):
                raise ValueError("Invalid gradient")
        torch.testing.assert_close(
            loss.stats["ref_rms"], loss.stats["balanced_rms"], rtol=1e-5, atol=1e-9
        )
        print(k, "backward OK", float(total.detach()), flush=True)
    with torch.no_grad():
        torch.testing.assert_close(
            anchor, forward_variant(models, "original", o, s)[0], atol=0, rtol=0
        )
    score_arm(work / "direct", tmp, ["4666"], m, 1, device)
    import cv2
    from diagnose_lwpd_e2_gate_causality import compose_rgb_y

    expected_rgb = compose_rgb_y(quantize(anchor), col)[0]
    np.testing.assert_array_equal(
        cv2.imread(str(work / "direct" / "rgb" / "4666.png")), expected_rgb
    )
    if not (work / "direct" / "rgb" / "4666.png").exists():
        raise ValueError("No direct image")
    dest = OUT / ("smoke_" + uuid4().hex[:12])
    work.rename(dest)
    print("Smoke OK, no training or registration", dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", choices=("preflight", "smoke", "pilot", "full", "train", "evaluate")
    )
    parser.add_argument("--epoch", type=int, choices=(5, 16))
    parser.add_argument("--arm", choices=tuple(ARMS))
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=4)
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--metric-profile", choices=("paper",), default="paper")
    cli = parser.parse_args()
    if cli.arm and cli.mode != "train":
        parser.error("--arm is only available for train")
    if cli.epoch and cli.mode not in ("train", "evaluate"):
        parser.error("--epoch is only for train/evaluate")
    args, splits, m, spec, digest = protocol()
    device = cuda_device("cuda")
    root = ROOT / digest[:12]
    dest = OUT / digest[:12]
    epoch = cli.epoch or (16 if cli.mode == "full" else 5)
    print("CUDA ready", root, dest, "| inherited Phase I:", E4, flush=True)
    if cli.mode == "preflight":
        return
    if cli.mode == "smoke":
        smoke(m, args, device)
        return
    root.mkdir(parents=True, exist_ok=True)
    lock = root / "protocol.json"
    if not lock.exists():
        temp = root / (uuid4().hex + ".tmp")
        write(temp, spec)
        temp.rename(lock)
    if read(lock) != spec:
        raise ValueError("Changed protocol")
    entries = []
    if cli.mode != "evaluate":
        for arm in [cli.arm] if cli.arm else ARMS:
            train_branch(root, arm, epoch, args, splits["train"], device, digest)
            entries.append(training_entry(root, arm, epoch, digest))
    if entries:
        control.full.register_many_safely(entries)
        entries = []
    if cli.mode != "train":
        missing = [k for k in ARMS if not ckpt(root, k, epoch).exists()]
        if missing:
            raise ValueError(f"Missing E{epoch} arms: {missing}")
        for cohort in ("dev", "confirm"):
            entries.extend(
                validation(
                    root, dest, epoch, cohort, m, spec, digest, cli.workers, device
                )
            )
    print("Completed", root, dest, flush=True)
    if entries:
        register_many(entries)


if __name__ == "__main__":
    main()
