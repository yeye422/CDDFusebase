"""Synthetic invariants for paired branch traces. No model or optimizer."""

import unittest


import numpy as np
import torch
import run_cddfuse_stage_audit as stage


class StageTest(unittest.TestCase):
    def test_stage_closure(self):
        values = np.ones((2, len(stage.STAGES)))
        values[0, 2:] = 2
        values[1, -1] = 0.5
        row = stage.stage_metrics(values)
        self.assertAlmostEqual(row["fusion_detail_change_db"], 0)
        self.assertAlmostEqual(row["fusion_change_db"], -20 * np.log10(2))
        self.assertAlmostEqual(row["head_detail_change_db"], -20 * np.log10(2))
        self.assertAlmostEqual(
            sum(row[k + "_step_db"] for k in stage.STAGES), row["sigmoid_db"]
        )
        for key in stage.GROUPS:
            self.assertAlmostEqual(
                row[key + "_change_db"],
                row[key + "_detail_change_db"] - row[key + "_base_change_db"],
            )

    def test_energy_match(self):
        x = torch.arange(16, dtype=torch.float32)
        y = -4 * x
        a, b = stage.equalize([x, y])
        torch.testing.assert_close(a, x)
        torch.testing.assert_close(b, -x)
        with self.assertRaises(ValueError):
            stage.equalize([x, x * 0])

    def test_spatial_control(self):
        z = torch.randn((1, 4, 16, 32), generator=torch.Generator().manual_seed(4))
        arms = stage.interventions(z)
        for v in arms.values():
            torch.testing.assert_close(v.mean((-2, -1)), z.mean((-2, -1)))
            torch.testing.assert_close((v - z).norm(), (arms["boost"] - z).norm())
        torch.testing.assert_close((arms["half"] + arms["boost"]) / 2, z)
        torch.testing.assert_close((arms["boost"] - z).roll(8, -1), arms["shift"] - z)

    def test_unpaired_data(self):
        x = dict(kind="point", source="opt", seed=0, scale=0.5, sign=1)
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            stage.summarize(
                None, {("S0", "a"): [x], ("D3", "a"): [dict(x, sign=-1)]}, ["a"]
            )

    def test_zero_denominator(self):
        with self.assertRaises(ValueError):
            stage.ratios([1.0, 0.0], [1.0, 1.0])
