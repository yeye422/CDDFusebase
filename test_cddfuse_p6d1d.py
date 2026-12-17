"""Controls and gradients on synthetic tensors and scene 4666. No optimizer step."""

import unittest
import torch
import run_cddfuse_p6d1d as r
from run_cddfuse_p6d1d import spatial as s


class SpatialTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        r.guard.configure()
        cls.device = r.d.cuda_device("cuda")
        cls.args, _, cls.m, cls.spec, cls.ev = r.protocol(cls.device)
        cls.loss = r.d.FP32Losses().to(cls.device)

    def rng(self):
        return torch.Generator(device=self.device).manual_seed(s.SEED)

    def test_archive(self):
        self.assertEqual(len(self.ev["cohorts"]["dev"]), 64)
        self.assertEqual(set(r.LEGACY.values()), {"C0", "C4", "C5_C4"})
        for k in r.LEGACY:
            with self.assertRaises(ValueError):
                r.fit(None, None, None, None, None, None, k)

    def test_controls(self):
        x = torch.linspace(0.2, 1, 128, device=self.device)
        active = x > 0.4
        before = torch.cuda.get_rng_state()
        shuffled = s.control(x, active, "D5", self.rng())
        self.assertTrue(torch.equal(before, torch.cuda.get_rng_state()))
        self.assertTrue(torch.equal(shuffled, s.control(x, active, "D5", self.rng())))
        self.assertTrue(torch.equal(shuffled[~active], x[~active]))
        self.assertFalse(torch.equal(shuffled, x))
        self.assertTrue(torch.equal(shuffled[active].sort().values, x[active]))
        self.assertTrue((s.control(x, active, "D3", None)[active] == 0.8662).all())
        self.assertTrue(
            (s.control(x, active, "D4", None)[active] == x[active].mean()).all()
        )

    def test_slopes(self):
        g = torch.tensor(
            [1.0, 3.0, 4.0, 5.0, 12.0, 6.0], device=self.device, requires_grad=True
        )
        o, b = torch.full_like(g, 2.0), torch.full_like(g, 10.0)
        valid = g.detach() < 20
        valid[-1] = False
        inside = valid & (g.detach() > o) & (g.detach() < b)
        for k in s.NEW:
            x = s.control(
                torch.linspace(0.2, 1, 6, device=self.device), inside, k, self.rng()
            )
            penalty, _ = s.interval(g, o, b, valid, "C4", x)
            grad = torch.autograd.grad(penalty.sum(), g)[0]
            torch.testing.assert_close(grad[inside], -x[inside])
            torch.testing.assert_close(grad[~inside], g.new_tensor([-1.0, 1.0, 1.0]))

    def test_empty(self):
        x = torch.zeros(1, 1, 12, 12, device=self.device)
        for k in s.NEW:
            total, stats, _ = s.components(
                k, x, x, x.clone().requires_grad_(), x, self.loss, self.rng()
            )
            r.guard.check_tensor_list(stats, k)
            self.assertEqual(int(stats["interval_pixels"]), 0)
            self.assertEqual(float(total), 0.0)

    def test_e4(self):
        parent = r.d.phase1_state()
        models, _, sched = r.b.setup(self.device, self.args, parent, torch.Generator())
        self.assertEqual(sched["encoder"].last_epoch, 4)
        o, sar = r.d.source_pair(r.p.image_pair(self.m, "4666"), self.device)[-1]
        for k in s.NEW:
            for module in models.values():
                module.zero_grad(set_to_none=True)
            total, stats = r.forward(
                models,
                k,
                o,
                sar,
                (sar > 0).float(),
                self.loss,
                True,
                generator=self.rng(),
            )
            r.guard.check_tensor_list(stats, k)
            (total / 8).backward()
            r.guard.gradients(models, r.KEYS)
            self.assertIn("encoder_c4", stats)
            print(
                k,
                *[
                    round(float(stats[h]), 7)
                    for h in (
                        "c4_alpha",
                        "interval_alpha",
                        "interval_std",
                        "alpha_corr",
                        "direction_cos",
                    )
                ]
            )
        for name, key in r.KEYS.items():
            torch.testing.assert_close(
                models[name].state_dict(),
                parent[key],
                check_device=False,
                rtol=0,
                atol=0,
            )
