"""Small synthetic CUDA checks and one known pair. No optimizer steps."""

import unittest
from copy import copy
import io
import torch
from pathlib import WindowsPath
import run_cddfuse_p6a as r
from run_cddfuse_p6a import net


class P6A(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = r.d.cuda_device("cuda")
        cls.args, pairs, cls.m, cls.spec = r.protocol(cls.device)
        r.train.seed_everything(42)
        cls.models = r.build(cls.device)
        cls.enc = cls.models["encoder"]

    def sample(self):
        x = torch.randn(2, 1, 64, 13, 15, device=self.device)
        return x[0], x[1], torch.ones_like(x[0, :, :1])

    def test_protocol(self):
        self.assertEqual(len(set(self.spec["train_ids"])), 1024)
        self.assertEqual(len(set(self.spec["dev"] + self.spec["confirm"])), 128)
        self.assertFalse(
            set(self.spec["train_ids"]) & set(self.spec["dev"] + self.spec["confirm"])
        )

    def test_adjoint(self):
        x, y, _ = self.sample()
        x, y = x[:, :32], y[:, :32]
        for atom in self.enc.atoms:
            f = atom.filters()
            ax = net.synth(x, f)
            torch.testing.assert_close(
                (ax * y).sum(), (x * net.adjoint(y, f)).sum(), atol=2e-5, rtol=2e-5
            )
            self.assertLessEqual(float(ax.norm()), float(x.norm()) + 1e-5)

    def test_sign_exchange_and_zero(self):
        x, y, _ = self.sample()
        t = 0.03
        u = net.grouped(x, y, t)
        torch.testing.assert_close(u, net.grouped(x, -y, t))
        torch.testing.assert_close(u, -net.grouped(-x, y, t))
        torch.testing.assert_close(u * y, net.grouped(y, x, t) * x)
        m = torch.ones_like(x[:, :1])
        prepared = self.enc.prepare((x, y), (m, m))
        codes = self.enc.solve(prepared)[0]
        swapped = self.enc.solve(prepared[::-1])[0]
        torch.testing.assert_close(codes, swapped[::-1])
        zero = torch.zeros_like(x, requires_grad=True)
        g = torch.autograd.grad(net.grouped(zero, zero, t).sum(), zero)[0]
        self.assertTrue(torch.isfinite(g).all())
        torch.testing.assert_close(net.grouped(x, zero, t), net.soft(x, t))

    def test_single_path(self):
        x, y, m = self.sample()
        m[..., 3:6, 2:9] = 0
        x.requires_grad_()
        y.requires_grad_()
        a, b = self.enc.detail_pair(x, y, m, "independent")[0]
        torch.testing.assert_close(a, self.enc.detail_single(x, 0))
        torch.testing.assert_close(b, self.enc.detail_single(y, 1, m))
        self.assertIsNone(torch.autograd.grad(a.sum(), y, allow_unused=True)[0])
        self.assertIsNone(torch.autograd.grad(b.sum(), x, allow_unused=True)[0])
        co, cs = self.enc.detail_pair(x, y, torch.zeros_like(m))[0]
        torch.testing.assert_close(co, a)
        self.assertEqual(torch.count_nonzero(cs).item(), 0)

    def test_two_step(self):
        x, y, m = self.sample()
        for steps in (1, 2):
            a = self.enc.detail_pair(x, y, m, steps=steps)[0][0]
            b = self.enc.detail_pair(x, -y, m, steps=steps)[0][0]
            torch.testing.assert_close(a, b)
            no = self.enc.detail_pair(x, y, m, "independent", steps=steps)[0][0]
            self.assertGreater((a[:, :32] - no[:, :32]).abs().max().item(), 0)
            change = (a[:, 32:] - no[:, 32:]).abs().max().item()
            if steps == 1:
                self.assertEqual(change, 0)
            else:
                self.assertGreater(change, 0)

    def test_controls(self):
        x, y, m = self.sample()
        m[..., 2:5, :] = 0
        p = self.enc.prepare((x, y), (torch.ones_like(m), m))
        z, t = self.enc.solve(p, keep_trace=True)
        q = self.enc.solve(p, "density", reference=t)[0]
        for u, v in zip(z, q):
            self.assertEqual(
                bool(((u[:, :32] * m) != 0).sum() == ((v[:, :32] * m) != 0).sum()), True
            )
        foreign = self.enc.detail_pair(x.flip(-1), y.flip(-1), m, keep_trace=True)[1]
        for mode in ["foreign", "permute", "shift1", "shift2", "shift4"]:
            other = self.enc.solve(
                p, mode, reference=foreign if mode == "foreign" else t
            )[0]
            self.assertGreater((other[0] - z[0]).abs().max().item(), 0)
        torch.testing.assert_close(self.enc.solve(p, "foreign", reference=t)[0], z)

    def test_single_scene_gradients(self):
        _, _, _, (o, s) = r.d.source_pair(r.p.image_pair(self.m, "4666"), self.device)
        for arm, phase in [("shared", 1), ("J2", 2), ("J3", 2)]:
            args = copy(self.args)
            args.run_name = arm
            for model in self.models.values():
                model.zero_grad(set_to_none=True)
            loss = (
                r.d.FP32Losses() if phase == 1 else r.exp.exp.AblationLoss("R5")
            ).to(self.device)
            with torch.autocast("cuda", dtype=torch.float16):
                total, _ = r.forward_loss(
                    self.models, loss, o, s, (s > 0).float(), phase, args
                )
            self.assertTrue(torch.isfinite(total))
            total.backward()
            for name in r.train.active_names(self.models, phase):
                for key, param in self.models[name].named_parameters():
                    self.assertTrue(
                        param.grad is not None and torch.isfinite(param.grad).all(),
                        (arm, name, key),
                    )
            if phase == 2:
                self.assertEqual(loss.count, 1)
            self.assertGreater(self.enc.log_tau.grad.abs().item(), 0)

    def test_initial_state_restore(self):
        opts = r.train.make_optimizers(self.models, self.args)
        sched = r.train.make_schedulers(opts, self.args)
        gen = torch.Generator().manual_seed(42)
        scaler = torch.amp.GradScaler("cuda", init_scale=1024.0)
        state = dict(
            args=vars(self.args),
            rng=r.d.capture(gen),
            scaler=scaler.state_dict(),
            optimizers={k: v.state_dict() for k, v in opts.items()},
            schedulers={k: v.state_dict() for k, v in sched.items()},
            **{v: self.models[k].state_dict() for k, v in r.KEYS.items()}
        )
        f = io.BytesIO()
        torch.save(state, f)
        f.seek(0)
        with torch.serialization.safe_globals([WindowsPath]):
            restored = torch.load(f, map_location="cpu", weights_only=True)
        gen.manual_seed(15)
        r.resume(restored, self.models, opts, sched, scaler, gen)
        self.assertEqual(gen.initial_seed(), 42)
