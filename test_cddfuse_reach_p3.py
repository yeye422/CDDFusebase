"""P3 synthetic checks, without real images or training."""

import unittest
import torch
import run_cddfuse_reach_p3 as r
from train_OS import OpticalSARLosses


class ReachTest(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(len(set(r.CASES)), 21)
        pairs = r.contrasts()
        self.assertEqual(len(pairs), len(set(pairs)))
        self.assertTrue(all(a in r.CASES and b in r.CASES and a != b for a, b in pairs))
        for s in r.SITES:
            self.assertIn(("L0_" + s, "L4_" + s), pairs)
        self.assertIn(("L0_A12_joint_in", "L0_A3_fused"), pairs)

    def test_calibration(self):
        obs, step, payload, n, hit = r.calibrate(lambda x: (0.75 * x, x), 0.001, 0.1)
        self.assertTrue(hit)
        self.assertAlmostEqual(obs, r.TARGET)
        self.assertEqual(step, payload)
        self.assertLessEqual(n, r.TRIALS)
        self.assertFalse(r.calibrate(lambda x: (0.0001 * x, x), 0.001, 0.1)[-1])
        with self.assertRaises(ValueError):
            r.calibrate(lambda x: (float("nan"), x), 0.001, 0.1)

    def test_targets_and_gradients(self):
        gen = torch.Generator().manual_seed(17)
        o, s, y = [torch.rand(1, 1, 12, 12, generator=gen) for _ in range(3)]
        s[:, :, :, :3] = 0
        zones = {
            k: torch.ones_like(s, dtype=torch.bool)
            for k in ("valid", "opt_private", "sar_private", "shared")
        }
        losses = OpticalSARLosses()
        t = r.targets(o, s, losses, zones)
        torch.testing.assert_close(t["ti"][s == 0], o[s == 0])
        torch.testing.assert_close(t["tg"][s == 0], losses.sobel(o)[s == 0])
        vectors, _, scales = r.objective_vectors(y, t, losses, o, s)
        torch.testing.assert_close(vectors["I"] + vectors["G"], vectors["L0"])
        for key in r.OBJECTIVES:
            x = y.clone().requires_grad_()
            loss = r.objective_values(r.components(x, t, losses.sobel), scales)[key]
            torch.testing.assert_close(
                vectors[key], torch.autograd.grad(loss, x)[0], atol=2e-6, rtol=1e-5
            )

    def test_identical_sources_no_gap(self):
        x = torch.linspace(0.1, 0.9, 64).view(1, 1, 8, 8)
        t = r.targets(
            x, x, OpticalSARLosses(), dict(valid=torch.ones_like(x, dtype=torch.bool))
        )
        self.assertFalse(t["mismatch"].any())
        self.assertEqual(float(t["gap"].max()), 0)

    def test_conflict_signs(self):
        x = torch.tensor([1.0, -1.0])
        self.assertAlmostEqual(r.cosine(x, -x), -1, places=6)
        self.assertIsNone(r.cosine(torch.zeros_like(x), x))


if __name__ == "__main__":
    unittest.main()
