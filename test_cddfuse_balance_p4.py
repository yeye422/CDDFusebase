"""P4 synthetic tests. No image inference."""

import unittest
from unittest.mock import patch
from pathlib import Path
import numpy as np
import torch
import run_cddfuse_balance_p4 as t


class P4Test(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(len(t.CASES), 47)
        self.assertEqual(len(set(t.CASES) - set(t.REUSE) - {t.A}), 40)
        self.assertTrue(set(t.REUSE.values()) <= set(t.r.CASES))
        pairs = t.contrasts()
        self.assertEqual(len(set(pairs)), len(pairs))
        self.assertTrue(all(a != b and a in t.CASES and b in t.CASES for a, b in pairs))
        for step in t.BALANCE_STEPS:
            self.assertEqual(t.mix_id("G", 0, step), t.mix_id("S", 0, step))
            self.assertEqual(t.mix_id("G", 100, step), t.name("G", 6, step))
            self.assertNotEqual(t.mix_id("S", 100, step), t.name("L4", 6, step))

    def test_normalization(self):
        i = torch.tensor([1.0, 0.0])
        g = torch.tensor([0.0, 65.0])
        for w in t.RATIOS:
            z = t.balanced(i, g, w)
            torch.testing.assert_close(z, t.balanced(i * 3, g * 0.02, w))
            self.assertAlmostEqual(float(z[1] / z.sum()), w / 100, places=6)
        self.assertTrue(torch.isfinite(t.balanced(i, i * 0, 25)).all())

    def test_quantized_rms(self):
        y = np.array([[0, 0], [0, 0]], np.uint8)
        ref = y.copy()
        ref[0, 0] = 1
        rms, f = t.dose(y, ref)
        self.assertAlmostEqual(rms, 0.5 / 255)
        self.assertEqual(f, 0.25)

    def test_archive_mapping(self):
        def fake(path):
            if path.name == "regional_scene.csv":
                return [
                    dict(
                        scene="x",
                        case=case,
                        scale=sc,
                        zone=z,
                        reference=src,
                        pixels="55",
                        **{k: "1" for k in t.p.REG}
                    )
                    for case in [t.A, *t.REUSE.values()]
                    for sc in t.p.SCALES
                    for z in t.p.ZONES
                    for src in ("opt", "sar")
                ]
            if path.name == "reach.csv":
                return [dict(scene="x", case=case) for case in t.REUSE.values()]
            return [dict(image="x", MI="7", **{k: "2" for k in t.p.EXTRA})]

        with patch.object(t.q, "table", side_effect=fake):
            data, reg, hist = t.archive(["x"], ["MI"])
            self.assertEqual(set(data["x"]), {t.A, *t.REUSE})
            self.assertEqual(len(hist), 6)
            self.assertEqual(len(reg["x"][t.A]), 20)
            with self.assertRaises(ValueError):
                t.archive(["z"], ["MI"])

    def test_matched_pairs(self):
        names = "MI FMI Qabf Nabf VIF SCD SSIM MS_SSIM".split()
        vals = np.zeros((3, len(t.CASES), len(names)))
        vals[0, 1, 3] = -1
        vals[1, 1, 3] = 1
        vals[2, -1, 3] = np.nan
        valid = np.ones(vals.shape[:2], bool)
        valid[1, 1] = False
        selected = [dict(scene=str(j), band="mock") for j in range(3)]
        dose = {
            (r["scene"], k): dict(
                saved_rms=0, float_rms=0, changed_fraction=0, delta_L0=0
            )
            for r in selected
            for k in t.ARMS
        }
        with patch.object(
            t, "contrasts", return_value=[(t.A, t.CASES[1])]
        ), patch.object(t, "rows") as save:
            t.paired_tables(Path("mock"), vals, valid, valid, selected, names, dose)
        nabf = next(row for row in save.call_args_list[0].args[2] if row[3] == "Nabf")
        self.assertEqual(nabf[4:6], (1, -1.0))
        self.assertEqual(nabf[-2:], (1, 0))


if __name__ == "__main__":
    unittest.main()
