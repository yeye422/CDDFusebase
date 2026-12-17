"""P6-D1 mathematical controls, one legacy scene, no parameter update."""

import unittest
import torch
import cddfuse_p6d1_targets as t
from run_cddfuse_factor_p4d import p, source_pair, cuda_device, FP32Losses


class Targets(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = cuda_device("cuda")
        cls.loss = FP32Losses().to(cls.device)
        cls.sobel = cls.loss.sobel
        torch.backends.cudnn.allow_tf32 = False

    def test_no_data(self):
        o = torch.rand(1, 1, 24, 24, device=self.device)
        z = t.targets(o, o * 0, self.sobel)
        torch.testing.assert_close(z["teacher"], o)
        torch.testing.assert_close(z["gt"], self.sobel(o))
        self.assertFalse(z["core"].any())

    def test_identity_and_batch(self):
        x = torch.rand(2, 1, 23, 27, device=self.device).clamp_min(0.01)
        z = t.targets(x, x, self.sobel)
        torch.testing.assert_close(z["teacher"], x, atol=1e-6, rtol=0)
        y = x.flip(0)
        z = t.targets(x, y, self.sobel)
        one = t.targets(x[:1], y[:1], self.sobel)
        torch.testing.assert_close(z["teacher"][:1], one["teacher"], atol=1e-6, rtol=0)

    def test_legacy_and_compatibility(self):
        o, s = source_pair(p.image_pair(p.read(p.MANIFEST), "4666"), self.device)[-1]
        z = t.targets(o, s, self.sobel)
        x = z["teacher"]
        self.assertTrue(bool((x >= 0).all() & (x <= 1).all()))
        self.assertFalse(x.requires_grad)
        y = ((o + s) * 0.5).requires_grad_()
        torch.testing.assert_close(
            t.fusion_loss("S0", y, z, self.sobel),
            self.loss.fusion_old(o, s, y, (s > 0).float(), 10.0),
        )
        self.assertLess(float(t.fusion_loss("S5", x, z, self.sobel)[0]), 1e-5)
        for k in ["S0", "S2", "S3", "S4pre", "S4", "S5"]:
            loss = t.fusion_loss(k, y, z, self.sobel)[0]
            self.assertTrue(torch.isfinite(torch.autograd.grad(loss, y)[0]).all())
        raw = t.targets(o, s, self.sobel, relative=False)
        for name, plan in [("raw", raw), ("relative", z)]:
            m = plan["core"]
            print(
                name,
                "SAR fraction",
                float(plan["take_s"][m].float().mean()),
                "selected mean",
                float(plan["selected"][m].mean()),
                "projected mean",
                float(plan["gt"][m].mean()),
                "original max mean",
                float(plan["tg"][m].mean()),
            )

    def test_adjoint_and_objective(self):
        k = t.sobel_kernel(self.sobel)
        x = torch.rand(1, 1, 16, 20, device=self.device)
        u = torch.rand(1, 2, 16, 20, device=self.device)
        torch.testing.assert_close(
            (t.signed(x, k) * u).sum(),
            (x * torch.nn.functional.conv_transpose2d(u, k, padding=1)).sum(),
            atol=2e-5,
            rtol=1e-5,
        )
        s = x.flip(-1)
        z = t.targets(x, s, self.sobel)
        g = torch.where(z["take_s"], t.signed(s, k), t.signed(x, k))

        def energy(v):
            return ((t.signed(v, k) - g) * z["core"]).square().sum() / 64 + 0.25 * (
                v - z["anchor"]
            ).square().sum()

        self.assertLessEqual(energy(z["teacher"]), energy(z["anchor"]))
