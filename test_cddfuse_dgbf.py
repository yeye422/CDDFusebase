"""CUDA contracts only: no training loop, no optimizer steps."""

import unittest
from unittest.mock import patch
import torch
import run_cddfuse_dgbf as r


class TestDGBF(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        r.guard.configure()
        cls.device = r.d.cuda_device("cuda")

    def setUp(self):
        torch.manual_seed(123)
        self.feats = tuple(
            torch.randn(1, 64, 13, 18, device=self.device, requires_grad=True)
            for _ in range(4)
        )

    def test_equal_initialization(self):
        before = torch.get_rng_state()
        modules = [r.selector(k, self.device) for k in r.net.ARMS]
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        torch.testing.assert_close(
            modules[0].state_dict(), modules[1].state_dict(), rtol=0, atol=0
        )
        for net in modules:
            self.assertEqual(sum(p.numel() for p in net.parameters()), 7680)
            merged, w = net(*self.feats)
            self.assertTrue((w == 0.5).all())
            torch.testing.assert_close(
                merged, self.feats[0] + self.feats[2], rtol=0, atol=0
            )
            merged.square().mean().backward()
            self.assertGreater(float(net.head.weight.grad.norm()), 0)
            self.assertEqual(float(net.context.weight.grad.norm()), 0)

    def test_inputs_and_symmetry(self):
        bo, do, bs, ds = self.feats
        for arm in r.net.ARMS:
            net = r.selector(arm, self.device)
            torch.nn.init.normal_(net.head.weight, std=0.2)
            y, w = net(bo, do, bs, ds)
            inverted, v = net(bs, ds, bo, do)
            torch.testing.assert_close(w.sum(1), torch.ones_like(bo))
            torch.testing.assert_close(y, inverted)
            torch.testing.assert_close(v, w.flip(1))
            self.assertTrue((net(bo, do, bo, do)[1] == 0.5).all())
            self.assertEqual(torch.equal(w, net(bo, ds, bs, do)[1]), arm == "C1")
            self.assertFalse(torch.equal(w, net(bs, do, bo, ds)[1]))
            # Equal values must reproduce the original sum, even with unequal scores.
            torch.testing.assert_close(net(bo, do, bo, ds)[0], bo + bo)
            for x in self.feats:
                x.grad = None
            y.sum().backward()
            self.assertIsNone(do.grad)
            self.assertIsNone(ds.grad)
            torch.testing.assert_close(bo.grad, 2 * w[:, 0])
            torch.testing.assert_close(bs.grad, 2 * w[:, 1])
            for name, p in net.named_parameters():
                self.assertTrue(
                    p.grad.isfinite().all() and p.grad.abs().sum() > 0, name
                )

    def test_reference_guards(self):
        with self.assertRaises(ValueError):
            r.fit(None, None, None, None, None, None, "C0")
        with self.assertRaises(ValueError):
            r.c.check_order(
                dict(
                    sample_order="a",
                    augmented_sha="wrong",
                    optimizer_steps=128,
                    skipped=0,
                ),
                dict(fingerprints=["a", "b"]),
            )

    def test_archive_1098(self):
        prior = r.p.read(r.c.OLD / "plan.json")
        meta = r.p.read(r.c.OLD / "run_metadata.json")
        hashes = prior["inputs"]["1098"]
        row, src = r.c.archived("C0", "1098", hashes, meta, prior)
        self.assertEqual(row["arm"], "B0")
        self.assertEqual(row["rgb"], r.p.sha(src))
        self.assertEqual(len(row["scores"]), 14)
        with self.assertRaises(ValueError):
            r.c.archived("C0", "1098", ["changed"], meta, prior)

    def test_probe_protocol(self):
        import numpy as np

        dx = np.eye(3)
        self.assertEqual(
            r.effects(dx, dx, dx.astype(bool)), dict(proj=1.0, gain=1.0, outside=0.0)
        )
        with self.assertRaises(FloatingPointError):
            r.effects(dx, dx * 0, dx.astype(bool))

    def test_b0_objective_and_gradients(self):
        args = r.d.control.control_args()
        args.amp = False
        o, s = torch.rand(2, 1, 1, 32, 32, device=self.device)
        s[:, :, :4] = 0
        mask = (s > 0).float()
        loss = r.d.FP32Losses().to(self.device)
        for arm in r.net.ARMS:
            models, opts, sched = r.setup(arm, args, self.device, torch.Generator())
            self.assertEqual(set(opts), set(r.KEYS))
            self.assertEqual(set(sched), set(r.KEYS))
            with patch.object(r.guard, "KEYS", r.KEYS):
                active = r.guard.check_modes(models, 2)
            r.train.set_train_mode(models, True, active)
            base = {k: models[k] for k in r.b.KEYS}
            ref, stats = r.b.forward(base, "B0", o, s, mask, loss)
            params = [p for m in base.values() for p in m.parameters()]
            grads = torch.autograd.grad(ref, params)
            total, parts = r.forward(models, arm, o, s, mask, loss, True)
            torch.testing.assert_close(total, ref, rtol=0, atol=1e-6)
            for k, v in stats.items():
                torch.testing.assert_close(parts[k], v)
            r.guard.check_tensor_list(parts, "B0-equivalence")
            total.backward()
            r.guard.gradients(models, active)
            torch.testing.assert_close(
                [v.grad for v in params], list(grads), atol=1e-6, rtol=1e-5
            )
            norms = r.guard.clip_checked(models, active, args.clip_grad)
            self.assertGreater(norms["selector"], 0)
            self.assertFalse(opts["selector"].state)


if __name__ == "__main__":
    unittest.main()
