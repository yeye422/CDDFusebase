"""CUDA regression tests. No parameter updates."""

import unittest
import torch
import run_cddfuse_p6d1c as c
from run_cddfuse_p6d1c import loss_c as L


class IntervalTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        c.guard.configure()
        cls.dev = c.d.cuda_device("cuda")
        cls.args, _, cls.m, cls.spec, cls.ev = c.protocol(cls.dev)
        cls.loss = c.d.FP32Losses().to(cls.dev)

    def test_archives(self):
        for k in c.LEGACY:
            state = c.state_for(None, self.spec, k)
            c.check_order(state["history"][0], self.spec)
        self.assertEqual(len(self.ev["cohorts"]["dev"]), 64)

    def test_slopes(self):
        g = torch.tensor(
            [1.0, 2.0, 4.0, 6.0, 8.0, 11.0], device=self.dev, requires_grad=True
        )
        o, s = torch.full_like(g, 2.0), torch.full_like(g, 10.0)
        for k, expected in [
            ("C2", [-1, -1, -0.8, -0.6, -0.4, 1]),
            ("C3", [-1, -0.75, -0.5, -0.5, -0.5, 1]),
        ]:
            loss, _ = L.interval(g, o, s, s > 0, k, g.new_tensor(0.5))
            torch.testing.assert_close(
                torch.autograd.grad(loss.sum(), g)[0], g.new_tensor(expected)
            )
        for k in L.CANDIDATES:
            torch.testing.assert_close(
                L.interval(g, s, o, o > 0, k, g.new_tensor(0.2))[0], (g - s).abs()
            )
            torch.testing.assert_close(
                L.interval(g, o, s, s < 0, k, g.new_tensor(0.2))[0], (g - o).abs()
            )

    def test_stats(self):
        o = torch.ones((1, 1, 32, 32), device=self.dev)
        s = o * 4
        self.assertAlmostEqual(float(L.scene_alpha(o, s, s > 0)), 0.4, places=5)
        self.assertAlmostEqual(float(L.scene_alpha(s, o, s > 0)), 1.0, places=5)
        torch.testing.assert_close(L.coherence(o, o > 0, self.loss.sobel), o * 0.5)
        edge = o.clone()
        edge[:, :, :, 16:] = 0.1
        self.assertGreater(
            float(L.coherence(edge, o > 0, self.loss.sobel)[0, 0, 16, 16]), 0.99
        )

    def test_baselines_and_matching(self):
        o, s, y = torch.rand(3, 1, 1, 32, 32, device=self.dev)
        s[:, :, :5] = 0
        y.requires_grad_()
        for k, b in c.LEGACY.items():
            args = o, s, y, (s > 0).float(), self.loss
            v = L.components(k, *args)[0]
            ref = c.b.components(b, *args)[0]
            torch.testing.assert_close(v, ref)
            torch.testing.assert_close(
                torch.autograd.grad(v, y)[0], torch.autograd.grad(ref, y)[0]
            )
        for k in L.CANDIDATES:
            v, t, grads = L.components("C5_" + k, *args)
            g = torch.autograd.grad(v - t["intensity"], y)[0]
            torch.testing.assert_close(g.norm(), grads["original"].norm())
            torch.testing.assert_close(g, t["scale"] * grads["candidate"])
            self.assertFalse(t["scale"].requires_grad)

    def test_single_scene(self):
        state = c.d.phase1_state()
        models, opts, sched = c.b.setup(self.dev, self.args, state, torch.Generator())
        self.assertEqual(sched["encoder"].last_epoch, 4)
        o, s = c.d.source_pair(c.p.image_pair(self.m, "4666"), self.dev)[-1]
        for k in ("C2", "C3", "C4", "C5_C2", "C5_C3", "C5_C4"):
            for model in models.values():
                model.zero_grad(set_to_none=True)
            total, stats = c.forward(models, k, o, s, (s > 0).float(), self.loss, True)
            c.guard.check_tensor_list(stats, k)
            (total / 8).backward()
            c.guard.gradients(models, c.KEYS)
            print(k, float(stats["interval_alpha"]), float(stats["match_error"]))
            self.assertIn("decoder_candidate", stats)
        for name, key in c.KEYS.items():
            torch.testing.assert_close(
                models[name].state_dict(),
                state[key],
                check_device=False,
                rtol=0,
                atol=0,
            )
