import unittest
import numpy as np

import run_e16_dominance as audit


class DominanceTests(unittest.TestCase):
    def test_copy_distance(self):
        y = np.array([255, 0, 2, 5, 6, 1], np.uint8)
        x = np.zeros_like(y)
        m = audit.distance(y, x, np.array([True] * 5 + [False]))
        self.assertEqual(m["mae"], 268 / 5)
        self.assertEqual([m[f"within_{n}"] for n in (0, 1, 2, 5)], [0.2, 0.2, 0.4, 0.6])

    def test_private_edges(self):
        shape = (8, 8)
        mask = np.ones(shape, bool)

        def vec(x, y):
            return tuple(np.full(shape, v, float) for v in (x, y, np.hypot(x, y)))

        refs = (vec(2, 0), vec(0, 1))
        for j in (0, 1):
            for k in (0, 1):
                m = audit.private(refs[k], refs, mask, j)
                self.assertEqual(m["retained"], float(k == j))
                self.assertEqual(m["increment"], float(k == j))
        self.assertAlmostEqual(
            audit.private(vec(1, 0.5), refs, mask, 0)["increment"], 0.5
        )
        self.assertIsNone(audit.private(refs[0], refs, ~mask, 0)["retained"])
        self.assertIsNone(
            audit.private(refs[0], (refs[0], refs[0]), mask, 0)["increment"]
        )

    def test_groups_and_common_support(self):
        self.assertEqual(
            [audit.band(x) for x in (0, 0.499, 0.5, 0.899, 0.9, 1)],
            ["low", "low", "mid", "mid", "high", "high"],
        )
        with self.assertRaises(ValueError):
            audit.band(np.nan)
        m = audit.paired(np.array([0, 2, 3, np.nan]), np.array([1, 3, np.nan, 8]))
        self.assertEqual((m["n"], m["delta"], m["ci_low"], m["ci_high"]), (2, 1, 1, 1))
        m = audit.paired(np.array([np.nan]), np.array([0]))
        self.assertEqual(m["n"], 0)
        self.assertIsNone(m["delta"])


if __name__ == "__main__":
    unittest.main()
