import unittest
import numpy as np
import run_cddfuse_conditional_p1 as p


class ConditionalP1(unittest.TestCase):
    def test_policy(self):
        cuts = dict(d_low=0.2, d_top=0.4, t_low=0.1, t_top=0.3)
        stat = dict(
            both_pixels=500,
            shared_pixels=200,
            disagreement_pixels=160,
            fine_texture_pixels=200,
            coarse_disagreement=0.4,
            sar_fine_texture=0.1,
        )
        self.assertEqual(p.policy(stat, cuts), ("disagreement", [0.024, 0.0]))
        stat.update(coarse_disagreement=0.2, sar_fine_texture=0.3)
        self.assertEqual(p.policy(stat, cuts), ("texture", [0.0, 0.096]))
        stat.update(coarse_disagreement=0.4)
        self.assertEqual(p.policy(stat, cuts), ("mixed", [0.0, 0.0]))
        self.assertEqual(p.policy(None, cuts), ("unsupported", [0.0, 0.0]))

    def test_identical_means_and_preserved_joint_distribution(self):
        data = [
            dict(scene=str(i), band=str(i // 5), adaptive=[i * 0.001, (10 - i) * 0.002])
            for i in range(10)
        ]
        p.allocate(data)
        for fixed, conditional in zip(p.CASES[1:4], p.CASES[4:7]):
            np.testing.assert_allclose(
                data[0]["arms"][fixed],
                np.mean([r["arms"][conditional] for r in data], axis=0),
            )
        for band in ["0", "1"]:
            block = [r for r in data if r["band"] == band]
            self.assertEqual(
                sorted(r["arms"]["shuffled_joint"] for r in block),
                sorted(r["adaptive"] for r in block),
            )
            self.assertTrue(all(r["scene"] != r["donor"] for r in block))

    def test_plan_exclusions(self):
        m, ids, _ = p.cohort()
        self.assertEqual(len(set(ids)), p.N)
        self.assertTrue(set(ids) <= set(map(str, m["splits"]["val"])))
        self.assertFalse(set(ids) & set(p.read(p.P0)["candidate_scene_ids"]))
        self.assertNotIn("4666", ids)

    def test_degenerate_rejected(self):
        with self.assertRaises(ValueError):
            p.allocate(
                [dict(scene=str(i), band="same", adaptive=[0.0, 0.0]) for i in range(4)]
            )


if __name__ == "__main__":
    unittest.main()
