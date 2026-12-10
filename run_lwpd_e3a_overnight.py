"""Sequential single-GPU E3-A night run with a shared wall-clock limit."""

import argparse
import json
from datetime import datetime
from pathlib import Path
import os
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent
ARMS = ("e3-3", "e3-1", "e3-2", "match-only", "cycle-only")
GRACE = 120
MIN_JOB = 180


def terminate_job(process):
    if process.poll() is not None:
        return
    if os.name == "nt":
        try:
            subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            pass
    if process.poll() is None:
        try:
            process.kill()
        except ProcessLookupError:
            pass
    process.wait(timeout=15)


def published_checkpoint(folder, *, partial_allowed=False):
    meta_file = folder / "run_metadata.json"
    if not meta_file.is_file():
        return None, None
    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    complete = meta.get("last_complete_checkpoint")
    name = complete or (meta["checkpoint"] if partial_allowed else None)
    path = folder / name if name else None
    return (path if path and path.is_file() else None), meta


class Night:
    def __init__(self, args):
        self.args = args
        self.started = time.monotonic()
        self.seconds = args.hours * 3600
        self.end = self.started + self.seconds
        self.final_reserve = min(2700., max(300., .14 * self.seconds))
        self.stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        self.output = Path("test_result/lwpd_e3a_overnight_v1") / self.stamp
        self.models = Path("models/lwpd_e3a_overnight_v1") / self.stamp
        self.output.mkdir(parents=True, exist_ok=False)
        self.models.mkdir(parents=True, exist_ok=False)
        self.events = []
        self.write("running")

    def write(self, status):
        payload = dict(status=status, budget_seconds=self.seconds, elapsed_seconds=time.monotonic()-self.started,
                       seed=self.args.seed, models_dir=self.models.as_posix(), results_dir=self.output.as_posix(),
                       jobs=self.events)
        tmp = self.output / "night_summary.json.tmp"
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        tmp.replace(self.output / "night_summary.json")

    def run(self, label, command, cutoff, *, train=False):
        start = time.monotonic()
        cutoff = min(cutoff, self.end)
        available = cutoff - start
        log = self.output / f"{label}.log"
        cmd = [sys.executable, "-B", "-u", "run_lwpd_e3a.py", *command, "--device", "cuda"]
        event = dict(job=label, command=cmd, log=log.as_posix(), allotted_seconds=max(0., available))
        self.events.append(event)
        if available < MIN_JOB:
            event.update(status="skipped_insufficient_time", seconds=0.)
            self.write("running")
            print(f"Skip {label}: less than {MIN_JOB:g}s available.", flush=True)
            return event
        if train:
            cmd.extend(("--deadline-unix", str(time.time()+available-GRACE),
                        "--checkpoint-every-updates", "16"))
        event["status"] = "running"
        self.write("running")
        print(f"Start {label}, budget {available/60:.1f} min, log {log}", flush=True)
        with log.open("wb") as handle:
            handle.write((subprocess.list2cmdline(cmd) + "\n").encode("utf-8"))
            handle.flush()
            try:
                proc = subprocess.Popen(cmd, cwd=HERE, stdout=handle, stderr=subprocess.STDOUT,
                                        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0)
            except OSError as error:
                event.update(status="launch_failed", error=str(error), seconds=time.monotonic()-start)
                self.write("running")
                return event
            try:
                code = proc.wait(timeout=max(0., cutoff-time.monotonic()))
                event.update(status="finished" if code == 0 else "failed", exit_code=code)
            except subprocess.TimeoutExpired:
                terminate_job(proc)
                event.update(status="timed_out", exit_code=proc.returncode)
            except KeyboardInterrupt:
                terminate_job(proc)
                event.update(status="interrupted", exit_code=proc.returncode, seconds=time.monotonic()-start)
                self.write("interrupted")
                raise
        event["seconds"] = time.monotonic()-start
        self.write("running")
        print(f"{label}: {event['status']} in {event['seconds']/60:.1f} min.", flush=True)
        return event

    def train(self, arm, train_set, epochs, cutoff):
        name = f"{arm}_{train_set}_seed{self.args.seed}"
        folder = self.models / f"{name}_{self.stamp}"
        event = self.run(f"train_{name}", (
            "train", "--arm", arm, "--train-set", train_set, "--epochs", str(epochs),
            "--seed", str(self.args.seed), "--output-dir", folder.as_posix(),
        ), cutoff, train=True)
        checkpoint, meta = published_checkpoint(folder, partial_allowed=train_set == "full8000")
        if meta is not None:
            event.update(completed_epochs=meta["completed_epochs"], budget_stop=meta["budget_stop"],
                         final_epoch_samples_seen=meta["final_epoch_samples_seen"],
                         published_checkpoint=meta["checkpoint"],
                         validation_checkpoint=checkpoint.as_posix() if checkpoint else None)
        elif event["status"] not in ("skipped_insufficient_time", "launch_failed"):
            candidates = sorted(folder.parent.glob(f".{folder.name}-pending-*/latest_budget.pth"))
            if candidates:
                event["recovery_checkpoint_unpublished"] = candidates[-1].as_posix()
        self.write("running")
        return checkpoint, meta, event

    def evaluate(self, label, checkpoints, cutoff, *, all_confidence=False):
        folder = self.output / f"{label}_{self.stamp}"
        cmd = ["eval", "--metric-profile", "paper", "--seed", str(self.args.seed),
               "--output-dir", folder.as_posix()]
        if all_confidence:
            cmd.append("--confidence-all")
        for checkpoint in checkpoints:
            cmd.extend(("--checkpoint", checkpoint.as_posix()))
        event = self.run(label, cmd, cutoff)
        valid = (folder / "run_metadata.json").is_file() and (folder / "paired_comparison.csv").is_file()
        event["full_val64_published"] = valid
        if valid:
            event["paired_csv"] = (folder / "paired_comparison.csv").as_posix()
        self.write("running")
        return event

    def execute(self):
        smoke = self.run("cuda_smoke", ("smoke",), self.started + min(420., .1*self.seconds))
        if smoke["status"] != "finished":
            return "cuda_smoke_failed"
        primary_cut = min(self.started + .24 * self.seconds, time.monotonic() + 2700.)
        primary, _, primary_job = self.train(ARMS[0], "pilot1024", 1, primary_cut)
        if primary is None:
            return "primary_pilot_without_complete_epoch"
        pilot_val = self.evaluate("val64_pilot_e3-3_confidence", [primary],
                                  min(self.started + .34*self.seconds, time.monotonic()+1500.),
                                  all_confidence=True)
        if not pilot_val["full_val64_published"]:
            return "primary_pilot_val64_incomplete"
        timing = pilot_val["seconds"]
        self.final_reserve = min(.32*self.seconds, max(self.final_reserve, timing*2.+300.))
        # Matched pilots share the schedule and use complete epochs only.
        peer_limit = self.started + .45*self.seconds
        suite_reserve = min(1500., max(300., timing*1.8+180.))
        matched = [primary]
        for arm in ARMS[1:]:
            cutoff = min(peer_limit-suite_reserve, time.monotonic()+max(480., primary_job["seconds"]*1.65+120.))
            candidate, _, _ = self.train(arm, "pilot1024", 1, cutoff)
            if candidate is not None:
                matched.append(candidate)
        if len(matched) > 1:
            self.evaluate("val64_pilot_matched", matched, peer_limit)
        # Use the predeclared full-data model independent of pilot metric rankings.
        train_cut = self.end - self.final_reserve
        checkpoint, meta, _ = self.train("e3-3", "full8000", self.args.full_epochs, train_cut)
        if checkpoint is None:
            return "pilot_validated_full_data_no_checkpoint"
        label = "val64_full8000_confidence" if meta["completed_epochs"] else "val64_full8000_partial_confidence"
        result = self.evaluate(label, [checkpoint], self.end, all_confidence=True)
        if not result["full_val64_published"]:
            return "pilot_validated_final_val64_incomplete"
        return "finished" if meta["completed_epochs"] else "finished_partial_full_data_epoch"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hours", type=float, default=6.)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--full-epochs", type=int, default=16, help="Upper limit before the wall-clock stop")
    parser.add_argument("--plan", action="store_true", help="Print scope and exit without launching any child")
    args = parser.parse_args()
    if not 1 <= args.hours <= 24 or args.full_epochs < 1:
        parser.error("Use 1–24 hours and at least one permitted full-data epoch")
    if args.plan:
        print(f"{args.hours:g}h wall-clock cap, one CUDA process at a time, seed {args.seed}")
        print("Smoke -> e3-3 pilot1024 + four val64 confidence conditions -> matched pilot arms "
              "with time remaining -> e3-3 full8000 (up to "
              f"{args.full_epochs} epochs) -> reserved final RGB-paper val64.")
        print("No test1000. Active training stops at a safe accumulation boundary before the hard cutoff.")
        return
    os.chdir(HERE)
    night = Night(args)
    print(f"Night log directory: {night.output.resolve()}", flush=True)
    try:
        status = night.execute()
    except KeyboardInterrupt:
        night.write("interrupted")
        raise SystemExit(130)
    except Exception:
        night.write("orchestration_failed")
        raise
    night.write(status)
    print(f"{status}: {night.output / 'night_summary.json'}", flush=True)
    if status not in ("finished", "finished_partial_full_data_epoch"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
