"""Complete the archived original CDDFuse R5 run, without rerunning other arms."""

import argparse
from unittest.mock import patch

import run_cddfuse_ratio_p4d2_resume as r

ARM = "R5"
E7_SHA = "d4167ab9eb9c65c8d1514485e0cc512f6d0e80f34cef19a24798ad4f6323f624"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["check", "train"])
    parser.add_argument("--device", choices=["cuda"], required=True)
    cli = parser.parse_args()
    args, splits, _, spec, digest = r.exp.protocol()
    if (
        digest != r.LOCK
        or r.exp.read(r.ROOT / "protocol.json") != spec
        or (args.variant, args.phase1_epochs, args.epochs, len(splits["train"]))
        != ("old_baseline", 4, 16, 8000)
    ):
        raise ValueError("R5 recipe mismatch")
    device = r.exp.cuda_device(cli.device)
    r.check_checkpoint(ARM, 7, E7_SHA)
    completed = [e for e in range(8, 17) if r.d.ckpt(r.ROOT, ARM, e).is_file()]
    if completed != list(range(8, 8 + len(completed))):
        raise ValueError("Gap in archived R5 checkpoints")
    last = 7 + len(completed)
    with patch.multiple(
        r.d, ARMS=r.exp.ARMS, AblationLoss=r.exp.AblationLoss, phase1_state=r.no_restart
    ):
        r.verify_restore(args, device, ARM, last)
        print("Original CDDFuse, Phase I 4 + Phase II R5 12, remaining:", 16 - last)
        if cli.mode == "check":
            return
        pending = []
        for e in range(8, 17):
            if e > last:
                r.d.train_branch(r.ROOT, ARM, e, args, splits["train"], device, digest)
            r.check_checkpoint(ARM, e)
            entry = r.d.training_entry(r.ROOT, ARM, e, digest)
            for field in ("id", "comparable_group", "method"):
                entry[field] = entry[field].replace("P4D", "P4D2")
            pending.append(entry)
            if e >= last:
                r.d.register_many(pending)
                pending = []
            print("Saved", r.d.ckpt(r.ROOT, ARM, e))


if __name__ == "__main__":
    main()
