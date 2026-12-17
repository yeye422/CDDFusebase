"""CUDA contract tests only. No optimizer steps or dataset iteration."""

import unittest
from pathlib import Path
from uuid import uuid4

import torch
from torch.nn import functional as F
import run_cddfuse_p7 as run
from cddfuse_p7 import ARMS, P7, blocks, geometry, synthesize


class TestP7(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        run.checks.configure()
        cls.device = run.d.cuda_device("cuda")
        cls.cfg = run.d.control.control_args()
        cls.loss = run.d.FP32Losses().to(cls.device)

    def setUp(self):
        torch.manual_seed(42)
        self.o, self.s = torch.rand(2, 1, 1, 32, 48, device=self.device)
        self.mask = (self.s > 0.1).float()

    def test_synthesis(self):
        mu = (
            torch.tensor([0, 1e-8, 0.25, 0.5, 0.99, 1], device=self.device)
            .view(-1, 1, 1, 1)
            .requires_grad_()
        )
        for scale in (0.0, 1e-10, 1.0, 1e4):
            h = (torch.randn(6, 4, 4, 4, device=self.device) * scale).requires_grad_()
            y = synthesize(mu, h, torch.ones_like(mu))
            self.assertTrue(y.min() >= -1e-6 and y.max() <= 1.000001)
            torch.testing.assert_close(
                y.mean(1, keepdim=True), mu.expand(-1, 1, 4, 4), rtol=0, atol=2e-7
            )
            grads = torch.autograd.grad(y[:, 0].sum(), (h, mu))
            self.assertTrue(all(t.isfinite().all() for t in grads))
            if scale == 0:
                self.assertGreater(float(grads[0].abs().sum()), 0)

    def test_mask_and_geometry(self):
        mean, rate, v, b = blocks(self.s, self.mask)
        torch.testing.assert_close(
            F.pixel_shuffle((mean + v) * b, 2), self.s * self.mask
        )
        for k in ("raw", "std", "log"):
            g, valid = geometry(mean, torch.zeros_like(rate), k)
            self.assertEqual(float(g.abs().sum() + valid.sum()), 0)
        g, _ = geometry(mean, rate, "raw")
        for k in ("std", "log"):
            self.assertFalse(torch.allclose(g, geometry(mean, rate, k)[0]))

    @torch.no_grad()
    def test_no_leak(self):
        o, s, m = self.o, self.s, self.mask
        for arm in ARMS:
            f = P7(arm).to(self.device).eval()
            torch.testing.assert_close(
                f(o, s, m, source="sar"), f(1 - o, s, m, source="sar")
            )
            torch.testing.assert_close(
                f(o, s, m, source="optical"), f(o, 1 - s, 1 - m, source="optical")
            )
            torch.testing.assert_close(
                f(o, s, m), f(o, s.masked_fill(m == 0, float("nan")), m)
            )
            self.assertTrue(f(o, s, m * 0).isfinite().all())
            with self.assertRaises(ValueError):
                f(o[:, :, :-1], s, m)

    def test_phase_gradients(self):
        for arm in ARMS:
            model = P7(arm).to(self.device)
            for phase in (1, 2):
                model.zero_grad(set_to_none=True)
                total, _ = run.objective(
                    model, self.loss, self.o, self.s, self.mask, phase, self.cfg
                )
                self.assertTrue(total.isfinite())
                total.backward()
                modules = dict(model.named_children())
                run.checks.gradients(modules, modules)
                for name, layer in modules.items():
                    self.assertGreater(
                        float(sum(p.grad.abs().sum() for p in layer.parameters())),
                        0,
                        (arm, phase, name),
                    )

    def test_paired_initialization(self):
        models = []
        for arm in ARMS:
            torch.manual_seed(42)
            models.append(P7(arm).to(self.device))
        for name, w in models[1].named_parameters():
            torch.testing.assert_close(w, models[2].state_dict()[name])
            if name in models[0].state_dict():
                torch.testing.assert_close(w, models[0].state_dict()[name])
        self.assertFalse(
            torch.allclose(
                models[1](self.o, self.s, self.mask),
                models[2](self.o, self.s, self.mask),
            )
        )

    def test_checkpoint_guard(self):
        folder = Path("tmp") / ("p7_contract_" + uuid4().hex)
        try:
            path = run.checkpoint(Path(folder), "A2", 1)
            gen = torch.Generator().manual_seed(42)
            state = dict(
                token="test",
                arm="A2",
                epoch=1,
                parent=None,
                rng=run.d.capture(gen),
                stats=dict(
                    epoch=1, steps=128, grad_min=0.1, update_min={"detail": 0.1}
                ),
            )
            run.d.snapshot(path, state)
            saved = run.read_state(path, "test", "A2", 1, None)
            run.d.restore(saved["rng"], gen)
            with self.assertRaises(ValueError):
                run.read_state(path, "test", "A5", 1, None)
            with self.assertRaises(ValueError):
                run.read_state(path, "test", "A2", 1, "other")
        finally:
            if path.exists():
                path.unlink()
                path.parent.rmdir()
                folder.rmdir()


if __name__ == "__main__":
    unittest.main()
