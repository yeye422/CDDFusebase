import unittest
from unittest.mock import patch, MagicMock
import numpy as np

import run_cddfuse_conditional_p2 as q


class P2Tests(unittest.TestCase):
    def test_oracle_protects_edges_and_information(self):
        keys = [*q.LIMITS, "Nabf"]
        x = np.zeros((2, 4, len(keys)))
        x[:, :, -1] = [0.12, 0.01, 0.02, 0.09]
        x[:, 2, keys.index("FMI")] = -0.01
        allowed = np.array([[True, False, True, True], [True, False, False, False]])
        pick = q.safe_choices(x, keys, allowed)
        np.testing.assert_array_equal(pick["oracle_guarded"], [3, 0])
        np.testing.assert_array_equal(pick["ceiling_Nabf"], [2, 0])
        x[0, 3, 0] = np.nan
        self.assertEqual(q.safe_choices(x, keys, allowed)["oracle_guarded"][0], 0)

    def test_holdout_not_used(self):
        rng = np.random.default_rng(4)
        x = rng.normal(size=(20, 4))
        y = rng.normal(size=20)
        fold = np.arange(20) % 5
        old = q.oof(x, y, fold)
        y[fold == 2] += 500.0
        np.testing.assert_allclose(q.oof(x, y, fold)[fold == 2], old[fold == 2])

    def test_shuffle(self):
        route = np.array([0, 1, 1, 2, 3, 4, 5, 6])
        group = np.array(["x"] * 4 + ["y"] * 4)
        v = q.shuffled(route, group, np.random.default_rng(5))
        for key in ("x", "y"):
            np.testing.assert_array_equal(np.sort(v[group == key]), route[group == key])

    def test_formal_reports_on_synthetic_inputs(self):
        import run_e2_aspr_pilot as helper

        doses = q.grid(0.007, 0.032)
        keys = [*doses, "band_mean", q.E, q.F, q.G, q.H]
        selected = []
        data, regions = {}, {}
        rng = np.random.default_rng(1)
        for i in range(20):
            scene = str(i)
            selected.append(
                dict(
                    scene=scene,
                    band=str(i % 2),
                    stratum="mock",
                    features=rng.normal(size=len(q.RAD + q.GEO)),
                    adaptive=[0.02, 0.004],
                )
            )
            data[scene] = {}
            regions[scene] = {}
            for k in keys:
                vec = rng.random(len(helper.METRICS))
                if i == 0 and k == q.F:
                    vec[helper.METRICS.index("MS_SSIM")] = np.nan
                data[scene][k] = (vec, [0.0] * 4, ())
                regions[scene][k] = {
                    (sc, z, ref): (100, *(1.0 for _ in q.p.REG))
                    for sc, z, ref, _, _ in q.p.GUARDS
                }
        captured = {}

        def collect(path, cols, rows):
            captured[path] = list(rows)

        from pathlib import Path

        work = Path("synthetic-p2")
        with patch.object(q.p, "rows", side_effect=collect), patch.object(
            q.p, "write"
        ), patch.object(q, "REPEATS", 12), patch.object(np, "save"), patch.object(
            Path, "mkdir"
        ), patch.object(
            helper, "summarize", return_value={}
        ) as summary:
            q.analyze(work, selected, doses, data, regions, False)
        outputs = summary.call_args.args[2]
        self.assertIn("oof_both", outputs)
        self.assertIn("oracle_guarded", outputs)
        self.assertTrue(all(len(t) == 20 for t in outputs.values()))
        perms = captured[work / "permutations.csv"]
        self.assertEqual([r[2] for r in perms if r[1] == "MS_SSIM"], [19, 19])
        self.assertEqual(len(captured[work / "interaction.csv"]), 5 * 14)


if __name__ == "__main__":
    unittest.main()
