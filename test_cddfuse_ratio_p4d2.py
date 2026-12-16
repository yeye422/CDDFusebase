import unittest
import torch
import run_cddfuse_ratio_p4d2 as r


class TestP4D2(unittest.TestCase):
    def setUp(self):
        gen = torch.Generator().manual_seed(12)
        self.o, self.s, self.y = [
            torch.rand(1, 1, 64, 64, generator=gen) for _ in range(3)
        ]
        self.y.requires_grad_()
        self.mask = (self.s > 0).float()
        self.loss = r.FP32Losses()

    def compute(self, k):
        return r.compute_loss(self.o, self.s, self.y, self.mask, self.loss, k)

    def grad(self, value):
        return torch.autograd.grad(value, self.y, retain_graph=True)[0]

    def test_arms(self):
        self.assertEqual(list(r.ARMS), ["R0", "R1", "R3", "R5"])
        self.assertIn(("R3", "R5"), r.comparisons())
        self.assertIn(("D6", "R3"), r.comparisons())
        self.assertIn(("D0", "R1"), r.comparisons())
        with self.assertRaises(ValueError):
            self.compute("R2")

    def test_original(self):
        expected = self.loss.fusion_old(self.o, self.s, self.y, self.mask, 10.0)[0]
        actual = self.compute("R0")[0]
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        torch.testing.assert_close(
            self.grad(actual), self.grad(expected), atol=0, rtol=0
        )

    def test_ratio(self):
        for k in ("R1", "R3", "R5"):
            value, terms, diag = self.compute(k)
            gi = self.grad(terms["intensity"]) * diag["weight_I"]
            gs = self.grad(value) - gi
            self.assertAlmostEqual(
                float(r.probe.rms(gs) / r.probe.rms(gi)), 3.0, places=5
            )
            torch.testing.assert_close(r.probe.rms(self.grad(value)), diag["ref_rms"])
            self.assertFalse(any(v.requires_grad for v in diag.values()))

    def test_weak_over(self):
        old = r.d.compute_loss(self.o, self.s, self.y, self.mask, self.loss, "D7")[2]
        stats = self.compute("R5")[2]
        self.assertGreater(float(old["weight_O"]), 0.0)
        torch.testing.assert_close(stats["weight_O"], old["weight_O"] * 0.25)
        for k in ("D", "P"):
            torch.testing.assert_close(stats["weight_" + k], old["weight_" + k])
        self.assertNotIn("weight_O", self.compute("R3")[2])


if __name__ == "__main__":
    unittest.main()
