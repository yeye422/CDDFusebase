"""Synthetic checks only. No dataset or checkpoint access."""

import unittest
from unittest.mock import patch
from pathlib import Path
import torch
import run_cddfuse_local_p2c as c


class P2CTests(unittest.TestCase):
    def setUp(self):
        gen = torch.Generator().manual_seed(10)
        self.features = [torch.randn(1, 8, 16, 16, generator=gen) for _ in range(4)]
        self.weights = torch.rand(5, 16, 16, generator=gen)
        self.weights[:, 4:7, 2:5] = 0
        self.offsets = c.shifts("123", (16, 16))

    def test_rms_and_guard(self):
        out = dict(c.local_deltas(self.features, self.weights, self.offsets))
        self.assertEqual(set(out), set(c.NEW))
        for k, (b, d) in out.items():
            self.assertAlmostEqual(
                float(c.rms(b) / c.rms(self.features[0])),
                0 if k == c.C4 else 0.024,
                places=6,
            )
            self.assertAlmostEqual(
                float(c.rms(d) / c.rms(self.features[3])),
                0 if k == c.C5 else 0.096,
                places=6,
            )
            if k in (c.C3, c.C4, c.C5, c.C6, c.C9):
                self.assertTrue(torch.all(b[..., 4:7, 2:5] == 0))
                self.assertTrue(torch.all(d[..., 4:7, 2:5] == 0))
        self.assertFalse(torch.allclose(out[c.C9][0], out[c.C6][0]))
        self.assertFalse(torch.allclose(out[c.C6][1], out[c.R6[0]][1]))

    def test_residual_is_orthogonal_and_bounded(self):
        x, y = self.features[:2]
        r = c.orthogonal(x, y)
        self.assertLess(float((r * x).sum(1).abs().max()), 3e-6)
        self.assertTrue((r.norm(dim=1) <= x.norm(dim=1) + 1e-6).all())
        self.assertTrue(torch.equal(c.orthogonal(x * 0, y), x * 0))

    def test_equal_control_and_shifts(self):
        self.assertEqual(c.shifts("123", (16, 16)), self.offsets)
        out = dict(
            c.local_deltas(self.features, torch.ones_like(self.weights), self.offsets)
        )
        for j in range(2):
            torch.testing.assert_close(
                out[c.C6][j], -c.STRENGTH[j] * self.features[3 * j]
            )
            torch.testing.assert_close(out[c.C9][j], out[c.U9][j])
        with self.assertRaises(ValueError):
            c.matched(torch.zeros(2), torch.tensor(1.0))

    def test_archived_guards_and_missing_data(self):
        rows = {}

        def store(path, keys, values):
            rows[path] = [
                dict(zip(keys, ("" if v is None else str(v) for v in r)))
                for r in values
            ]

        work = Path("mock")
        archive = c.P2 / "region_guards.csv"
        header = (
            "scene",
            "case",
            "scale",
            "zone",
            "source",
            "metric",
            "limit",
            "delta",
            "pass",
        )
        store(
            archive,
            header,
            (
                ("x", k, sc, z, src, name, limit, 0, True)
                for k in c.REFS
                for sc, z, src, name, limit in c.p.GUARDS
            ),
        )
        reg = {
            "x": {
                k: {
                    (sc, z, src): (100, *([1.0] * len(c.p.REG)))
                    for sc, z, src, _, _ in c.p.GUARDS
                }
                for k in (c.A, *c.NEW)
            }
        }
        reg["x"][c.C9]["coarse", "shared", "sar"] = (0, *([None] * len(c.p.REG)))
        with patch.object(c.q, "table", side_effect=rows.__getitem__), patch.object(
            c.p, "rows", side_effect=store
        ), patch.object(c, "rows", side_effect=store):
            result = c.guard_report(work, ["x"], reg, False)
            self.assertEqual(result[c.C9], (0, 1, 0))
            self.assertEqual(result[c.C2], (0, 0, 1))
            rows[archive].pop()
            with self.assertRaises(ValueError):
                c.guard_report(work, ["x"], reg, False)


if __name__ == "__main__":
    unittest.main()
