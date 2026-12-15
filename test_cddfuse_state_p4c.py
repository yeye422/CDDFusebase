import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import run_cddfuse_state_p4c as t


class StateTest(unittest.TestCase):
    def test_split(self):
        valid = list(map(str, range(1000)))
        ids = t.reserve(valid, valid[:200], valid[200:400], valid[400:600])
        self.assertEqual(len(set(ids)), 160)
        self.assertTrue(set(ids).isdisjoint(valid[:600]))
        self.assertEqual(
            ids, t.reserve(valid[::-1], valid[:200], valid[200:400], valid[400:600])
        )

    def test_rules(self):
        x = np.array(
            [
                [0.2, 0.01, 0.004, 0.006, 0.1, 0.5, 0.05],
                [0.04, 0.1, 0.05, 0.05, 0.5, 0.2, 2.5],
            ]
        )
        self.assertEqual(t.rules(x)["C7_abstain"].tolist(), [0, 2])
        self.assertEqual(t.rules(x)["C4_ratio"].tolist(), [1, 2])
        self.assertAlmostEqual(t.continuous(0.01), 0.0015)
        self.assertAlmostEqual(t.continuous(0.065), 0.00225)
        self.assertAlmostEqual(t.continuous(0.2), 0.003)

    def test_oof_isolated(self):
        rng = np.random.default_rng(9)
        x = rng.normal(size=(25, 7))
        y = rng.normal(size=(25, 7))
        pred, fold = t.crossfit(x, y)
        y[fold == 3] += 20
        updated, _ = t.crossfit(x, y)
        np.testing.assert_array_equal(pred[fold == 3], updated[fold == 3])

    def test_guarded_oracle(self):
        names = "MI Qabf Nabf VIF FMI SCD SSIM MS_SSIM".split()
        x = np.zeros((3, 2, len(names)))
        x[:, 1, 0] = 0.08
        x[1, 1, 4] = -0.03
        passed = np.ones((3, 2), bool)
        passed[2, 1] = False
        self.assertEqual(t.utility(x, passed, names).argmax(1).tolist(), [1, 0, 0])

    def test_permutation_within_band(self):
        route = np.array([1, 1, 2, 0, 0, 1, 1, 0])
        bands = np.arange(8) // 4
        perm = t.q.shuffled(route, bands, np.random.default_rng(4))
        for group in (0, 1):
            np.testing.assert_array_equal(
                np.sort(perm[bands == group]), np.sort(route[bands == group])
            )

    def test_confirm_choices_independent_of_scores(self):
        from run_e2_aspr_pilot import METRICS

        rng = np.random.default_rng(12)
        x = rng.random((10, 7))
        model = t.fit(x, rng.random((10, 7)))
        sel = [dict(scene=str(i), band=str(i % 2)) for i in range(10)]
        actions = [*t.BANK, t.CONT]
        doses = {(r["scene"], k): 0.0015 for r in sel for k in actions}

        def simulate():
            data = {
                r["scene"]: {k: (rng.random(14), [0] * 4, ()) for k in actions}
                for r in sel
            }
            saved = {}

            def save(path, cols, records):
                saved[path.name] = list(records)

            with patch.object(t, "rows", side_effect=save), patch.object(
                t, "write"
            ), patch.object(t, "REPEATS", 4), patch.object(Path, "mkdir"), patch(
                "run_e2_aspr_pilot.summarize", return_value={}
            ), patch.object(
                t, "fit", side_effect=AssertionError("refit")
            ):
                t.analyze(
                    Path("mock"),
                    sel,
                    "confirm",
                    model,
                    data,
                    np.ones((10, 8), bool),
                    doses,
                    x,
                    list(METRICS),
                )
            self.assertTrue(saved["permutations.csv"])
            return [v[2] for v in saved["routes.csv"] if v[1] == "C10_predict"]

        first = simulate()
        self.assertEqual(len(first), 10)
        self.assertEqual(first, simulate())


if __name__ == "__main__":
    unittest.main()
