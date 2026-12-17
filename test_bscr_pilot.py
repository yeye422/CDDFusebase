"""Unit checks for BSCR checkpoint auditing and common-scene pairing."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

import run_cddfuse_bscr as pilot


class PilotTest(unittest.TestCase):
    def test_optimizer_order(self):
        opt = dict(
            param_groups=[dict(params=[0, 1])],
            state={
                i: dict(step=n, exp_avg=torch.ones(1), exp_avg_sq=torch.ones(1))
                for i, n in enumerate((4128, 128))
            },
        )
        pilot.check_adam(opt, [4128, 128])
        with self.assertRaises(ValueError):
            pilot.check_adam(opt, [128, 4128])

    def test_no_baseline_training(self):
        for arm in ("R0", "R2mix"):
            with self.assertRaises(ValueError):
                pilot.fit(None, None, None, None, None, None, arm)

    def test_pairing(self):
        records = {}
        ids = ["a", "b", "c"]
        for arm in pilot.ARMS:
            for i in ids:
                trials = []
                for kind in ("point", "line"):
                    for scale in (0.5, 1.0):
                        t = dict(kind=kind, seed=0, sign=1, scale=scale)
                        for r in pilot.ROUTES:
                            for f, v in zip(pilot.FIELDS, (1, 2, 1)):
                                t[r + "_" + f] = v
                        trials.append(t)
                records[arm, i] = dict(
                    scores=[1.0] * 14,
                    layout={},
                    trials=trials,
                    extra=dict(sar_private_S_projection=1, sar_private_S_overshoot=0),
                )
        records["R1", "c"]["scores"][0] = None
        records["R3", "a"]["scores"][0] = 2
        records["R2", "c"]["trials"][1]["detail_gain"] = 0
        diag = pilot.diagnostics(records["R2", "c"])
        self.assertIsNone(diag["point_line_detail_cos_1.0"])
        self.assertEqual(diag["point_line_detail_outside_fraction_0.5"], 0.25)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for arm in pilot.ARMS:
                (root / arm).mkdir()
            pilot.summary(root, ids, records, False)
            with (root / "paired_comparison.csv").open(encoding="utf-8-sig") as f:
                rows = {
                    r["metric"]: r
                    for r in csv.DictReader(f)
                    if r["contrast"] == "R3-R0"
                }
            self.assertEqual(rows["EN"]["n"], "2")
            self.assertEqual(float(rows["EN"]["delta"]), 0.5)
            self.assertEqual(rows["point_line_detail_cos_1.0"]["n"], "2")
            self.assertEqual(rows["point_line_detail_cos_0.5"]["n"], "3")


if __name__ == "__main__":
    unittest.main()
