"""Synthetic invariants for the frozen E5 diagnostic. No data or model required."""

import unittest
import torch
import run_cddfuse_branch_audit as audit


class BranchTest(unittest.TestCase):
    def test_geometry(self):
        x = torch.tensor([[1.0, 1.0]])
        y = torch.tensor([[1.0, -1.0]])
        row = audit.geometry(x, y)
        self.assertEqual(row["destructive"], 0.5)
        self.assertEqual(row["opposing_pixels"], 0.5)
        self.assertEqual(row["diff_fraction"], 0.5)
        self.assertIsNone(audit.geometry(0 * x, 0 * y)["cosine"])

    def test_source_distance(self):
        x = torch.ones(4)
        self.assertEqual(audit.separation(x, x), 0.0)
        self.assertEqual(audit.separation(x, -x), 1.0)
        self.assertEqual(audit.separation(x, x * 0), 0.5)

    def test_location(self):
        x = torch.randn((1, 3, 16, 32), generator=torch.Generator().manual_seed(42))
        keep = torch.ones(16, 32, dtype=torch.bool)
        gap = audit.positional_gap(torch.cat((x, x)), keep, keep.numpy())
        self.assertGreater(gap, 0.8)

    def test_controls(self):
        g = torch.Generator().manual_seed(13)
        u, v = torch.randn(2, 1, 4, 8, 16, generator=g)
        content = {k: (u, v) for k in audit.BRANCHES}
        arms = {name: z for name, _, z in audit.variants(content)}
        self.assertEqual(set(arms), set(audit.ARMS[1:]))
        for branch in audit.BRANCHES:
            x, y = arms[branch + "_opt"], arms[branch + "_sar"]
            torch.testing.assert_close((x + y) / 2, u + v)
            torch.testing.assert_close(x - y, 2 * audit.STEP * (u - v))
            torch.testing.assert_close(
                (x - (u + v)).norm(), (arms[branch + "_opt_shift"] - (u + v)).norm()
            )
