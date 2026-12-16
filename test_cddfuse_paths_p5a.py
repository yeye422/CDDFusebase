import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import run_cddfuse_paths_p5a as a


class Paths(unittest.TestCase):
    def test_interaction_and_cancellation(self):
        x = np.array([1.0, -2.0])
        zero = x * 0
        b, d, h, y, err = a.effects(zero, x, -2 * x, x)
        np.testing.assert_equal(b, 2 * x)
        np.testing.assert_equal(d, -x)
        np.testing.assert_equal(h, 2 * x)
        self.assertEqual(err, 0)
        v = a.measures(x, np.array([True, False]), b, d, h, y, x * 4, x * 2)
        self.assertAlmostEqual(v["cross"], -2)
        self.assertAlmostEqual(v["opt_proj"], 2)
        self.assertAlmostEqual(v["base_fraction"], 0.8)
        self.assertAlmostEqual(v["sar_gain"], 1)

    def test_matched(self):
        s = np.full((96, 96), 128, np.uint8)
        s[:30] = 0
        s[:, 55:65] = 255
        info, m = a.layout(s, s)
        items = list(a.probes(s, info, m))
        self.assertEqual(len(items), 6)
        for _, _, x, mask in items:
            np.testing.assert_equal(mask, items[0][3])
            self.assertTrue((s[mask] == 128).all())
            self.assertAlmostEqual(x.sum(), 0)
            self.assertAlmostEqual((x * x).sum(), 36 * len(info["centers"]))

    def test_scene_pairing(self):
        records = []
        for i in (1, 2, 3):
            for k, shift in zip(a.HASHES, (0, 2)):
                for scale in (1.0, 0.5):
                    for sign in (1, -1):
                        x = np.ones(2)
                        b = x * (i + shift + sign * 0.1)
                        v = a.measures(x, x > 0, b, x, x * 0, b + x, x, x)
                        records.append(
                            dict(
                                scene=i,
                                arm=k,
                                kind="grain",
                                scale=scale,
                                sign=sign,
                                **v
                            )
                        )
        with patch.object(a, "table") as save:
            a.analyze(Path("."), records)
        rows = save.call_args.args[1]
        row = next(r for r in rows if r["metric"] == "sar_proj" and r["scale"] == 1)
        self.assertEqual(row["n"], 3)
        self.assertAlmostEqual(row["delta_low"], 2)
        self.assertAlmostEqual(row["delta_high"], 2)
