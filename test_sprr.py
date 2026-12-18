import unittest
from unittest.mock import patch
import torch

import cddfuse_sprr as net
import run_sprr as run


class OutputTest(unittest.TestCase):
    def test_skip_and_endpoints(self):
        x = torch.tensor([[[[0.0, 0.25, 0.75, 1.0]]]])
        z = torch.zeros_like(x, requires_grad=True)
        torch.testing.assert_close(
            net.render("SPRR1", z, x), net.render("SPRR1", z, 1 - x)
        )
        y = net.render("SPRR2", z, x)
        torch.testing.assert_close(y, x.clamp(net.EPS, 1 - net.EPS))
        self.assertTrue(torch.isfinite(torch.autograd.grad(y.sum(), z)[0]).all())
        torch.testing.assert_close(net.render("SPRR2", z, None), z.sigmoid())

    def test_bounded_gates(self):
        x = torch.linspace(0, 1, 100).view(1, 1, 10, 10)
        z = torch.randn(1, 2, 10, 10) * 8
        p, n = (z + net.GATE_OFFSET).sigmoid().chunk(2, 1)
        y = net.render("SPRR3", z, x)
        torch.testing.assert_close(y, x + (1 - x) * p - x * n)
        self.assertTrue(((y >= 0) & (y <= 1)).all())
        off = torch.full_like(z, -100.0)
        torch.testing.assert_close(net.render("SPRR3", off, x), x)
        torch.testing.assert_close(
            net.render("SPRR3", off, None), torch.full_like(x, 0.5)
        )

    def test_protect_baseline(self):
        with self.assertRaises(ValueError):
            run.fit(run.CONTROL, *([None] * 9))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA")
    def test_both_phases_without_optimizer(self):
        device = torch.device("cuda")
        args = run.d.control.control_args()
        reference = run.build(run.CONTROL, device)
        loss = run.d.FP32Losses().to(device)
        o, s = torch.rand(2, 1, 1, 32, 32, device=device).unbind()
        mask = torch.ones_like(s)
        for k in net.ARMS:
            with self.subTest(k=k):
                models = run.build(k, device)
                for key in ("encoder", "base_fuse", "detail_fuse"):
                    torch.testing.assert_close(
                        models[key].state_dict(),
                        reference[key].state_dict(),
                        rtol=0,
                        atol=0,
                    )
                dec = models["decoder"]
                torch.testing.assert_close(
                    dec.output[-1].weight[:1], reference["decoder"].output[-1].weight
                )
                self.assertEqual(
                    sum(w.numel() for w in dec.output.parameters()),
                    19008 if k == "SPRR3" else 18720,
                )
                state = {v: models[name].state_dict() for name, v in run.b.KEYS.items()}
                run.train.load_model_weights(models, state)
                with patch.object(run.train, "cc", run.fp32_cc), torch.autocast("cuda"):
                    recon, _ = run.train.forward_loss(models, loss, o, s, mask, 1, args)
                self.assertTrue(torch.isfinite(recon))
                grad = torch.autograd.grad(recon, dec.output[-1].weight)[0]
                self.assertTrue(torch.isfinite(grad).all())
                with patch.dict(run.b.DESIGN, {k: run.b.DESIGN["B0"]}):
                    total, stats = run.b.forward(models, k, o, s, mask, loss, True)
                self.assertTrue(torch.isfinite(total))
                self.assertIn("match_error", stats)
                g = torch.autograd.grad(total, dec.output[-1].weight)[0]
                self.assertTrue(
                    torch.isfinite(g).all() and (g.flatten(1).norm(dim=1) > 0).all()
                )


if __name__ == "__main__":
    unittest.main()
