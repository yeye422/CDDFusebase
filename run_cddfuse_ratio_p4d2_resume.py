"""Resume only the archived P4-D2 arms, preserving their E5 protocol."""

import argparse
from unittest.mock import patch

import torch
import run_cddfuse_ratio_p4d2 as exp

d = exp.d
LOCK = "5842114627a6977fe72b805fa0252e3edc75d2aaf72342cf913a144be58e5f19"
ROOT = exp.ROOT / LOCK[:12]
DEST = exp.OUT / LOCK[:12]
ARMS = ("R0", "R1", "R3", "R5")


def check_checkpoint(arm, epoch, expected_hash=None):
    path = d.ckpt(ROOT, arm, epoch)
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}; refusing to restart from E4")
    if expected_hash and exp.sha(path) != expected_hash:
        raise ValueError(f"Archived checkpoint changed: {path}")
    state = d.load_state(path)
    args = state["args"]
    if (
        state["epoch"] + 1 != epoch
        or args["p4d_arm"] != arm
        or args["p4d_protocol"] != LOCK
        or args["p4d_init_sha256"] != d.E4_SHA
        or not state["scaler"]
        or not {"cpu", "cuda", "python", "numpy", "loader"} <= state["rng"].keys()
        or [v["epoch"] for v in state["history"]] != list(range(5, epoch + 1))
    ):
        raise ValueError(f"Unexpected state: {path}")
    return state


def verify_restore(args, device, arm, epoch):
    # No loader iteration or optimizer update.
    models = d.train.build_models(device, args.variant)
    opts = d.train.make_optimizers(models, args)
    sched = d.train.make_schedulers(opts, args)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024.0)
    gen = torch.Generator()
    history = d.restore_training(
        models, opts, sched, scaler, gen, ROOT, arm, epoch, LOCK
    )
    state = check_checkpoint(arm, epoch)
    if history != state["history"] or scaler.state_dict() != state["scaler"]:
        raise ValueError("Resume history or AMP mismatch")
    for k in opts:
        if not opts[k].state or sched[k].state_dict() != state["schedulers"][k]:
            raise ValueError("Missing optimizer state or scheduler mismatch: " + k)
    for k, v in d.capture(gen).items():
        old = state["rng"][k]
        if not (torch.equal(v, old) if torch.is_tensor(v) else v == old):
            raise ValueError("RNG restore failed: " + k)
    print(f"{arm} E{epoch} restore OK", flush=True)


def no_restart():
    raise RuntimeError("Phase I fallback is disabled for continuation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["all", "preflight", "train", "evaluate"])
    parser.add_argument("--until", type=int, choices=(6, 7), default=7)
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=4)
    parser.add_argument("--device", choices=["cuda"], default="cuda")
    parser.add_argument("--metric-profile", choices=["paper"], default="paper")
    cli = parser.parse_args()
    args, splits, m, spec, digest = exp.protocol()
    if (
        digest != LOCK
        or exp.read(ROOT / "protocol.json") != spec
        or tuple(exp.ARMS) != ARMS
    ):
        raise ValueError("P4-D2 protocol drift")
    device = exp.cuda_device(cli.device)
    for arm in ARMS:
        hashes = {
            exp.read(DEST / f"e5_{c}" / "run_metadata.json")["checkpoint_hashes"][arm]
            for c in ("dev", "confirm")
        }
        if len(hashes) != 1:
            raise ValueError("E5 archive mismatch")
        check_checkpoint(arm, 5, hashes.pop())
    # Exclude the old E5-only D arms from both evaluation and pair generation.
    with patch.multiple(
        d, ARMS=exp.ARMS, AblationLoss=exp.AblationLoss, phase1_state=no_restart
    ), patch.object(exp, "REUSE", ()):
        if cli.mode == "preflight":
            for arm in ARMS:
                last = max(
                    e for e in range(5, cli.until + 1) if d.ckpt(ROOT, arm, e).exists()
                )
                verify_restore(args, device, arm, last)
            print("Planned contrasts:", exp.comparisons())
            return
        for epoch in range(6, cli.until + 1):
            entries = []
            for arm in ARMS:
                check_checkpoint(arm, epoch - 1)
                if cli.mode != "evaluate":
                    d.train_branch(
                        ROOT, arm, epoch, args, splits["train"], device, LOCK
                    )
                check_checkpoint(arm, epoch)
                entry = d.training_entry(ROOT, arm, epoch, LOCK)
                for field in ("id", "comparable_group", "method"):
                    entry[field] = entry[field].replace("P4D", "P4D2")
                entries.append(entry)
            d.full.register_many_safely(entries)
            if cli.mode != "train":
                results = []
                for cohort in ("dev", "confirm"):
                    results.extend(
                        exp.validation(
                            ROOT,
                            DEST,
                            epoch,
                            cohort,
                            m,
                            spec,
                            LOCK,
                            cli.workers,
                            device,
                        )
                    )
                exp.register_many(results)
            print("Completed", cli.mode, "E", epoch, DEST, flush=True)


if __name__ == "__main__":
    main()
