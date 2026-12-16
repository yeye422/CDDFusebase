"""CUDA unit tests and one-pair gradient checks, no parameter updates."""

import io
import unittest
from pathlib import WindowsPath
from unittest.mock import patch
import torch
import run_cddfuse_p5c as r


class TestP5C(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = r.d.cuda_device("cuda")
        cls.args, _, m, _, cls.plan = r.protocol(cls.device)
        _, _, _, cls.sources = r.d.source_pair(r.p.image_pair(m, "4666"), cls.device)

    def build(self, arm):
        r.train.seed_everything(42)
        return r.build(arm, self.device)

    def test_split(self):
        dev, confirm = map(set, self.plan["cohorts"].values())
        self.assertEqual(len(dev | confirm), 128)
        self.assertFalse((dev | confirm) & set(self.plan["excluded"]))

    def test_rotation(self):
        v, w, t = torch.randn(3, 2, 24, 13, 15, device=self.device)
        l, h = r.arch.rotate(v, w, t)
        torch.testing.assert_close(
            l.square() + h.square(), v.square() + w.square(), atol=3e-6, rtol=1e-6
        )
        u, z = r.arch.rotate(l, h, -t)
        torch.testing.assert_close(u, v)
        torch.testing.assert_close(z, w)

    def test_initialization(self):
        models = [self.build(k) for k in r.ARMS]
        for model in models[1:]:
            for name in ("decoder", "base_fuse", "detail_fuse"):
                torch.testing.assert_close(
                    model[name].state_dict(),
                    models[0][name].state_dict(),
                    atol=0,
                    rtol=0,
                )
            for name in ("patch_embed", "encoder_level1"):
                torch.testing.assert_close(
                    getattr(model["encoder"], name).state_dict(),
                    getattr(models[0]["encoder"], name).state_dict(),
                    atol=0,
                    rtol=0,
                )
            for name in ("structure", "detail"):
                torch.testing.assert_close(
                    getattr(model["encoder"], name).state_dict(),
                    getattr(models[1]["encoder"], name).state_dict(),
                    atol=0,
                    rtol=0,
                )
        x = torch.randn(2, 64, 14, 18, device=self.device)
        fixed = models[2]["encoder"].split(x)
        dynamic = models[3]["encoder"].split(x)
        torch.testing.assert_close(fixed[:2], dynamic[:2], rtol=0, atol=0)
        self.assertEqual(r.count(models[3]) - r.count(models[2]), 528)
        with torch.no_grad():
            models[3]["encoder"].angles[-1].weight.normal_()
            u, v, t = models[3]["encoder"].split(x)
            self.assertGreater(t.std().item(), 0)
            torch.testing.assert_close(
                u.square().sum(1) + v.square().sum(1), x.square().sum(1)
            )

    def test_gradient_paths(self):
        o, s = self.sources
        for arm in r.ARMS[1:]:
            models = self.build(arm)
            for phase in (1, 2):
                for m in models.values():
                    m.zero_grad(set_to_none=True)
                loss = (
                    r.d.FP32Losses() if phase == 1 else r.exp.exp.AblationLoss("R5")
                ).to(self.device)
                with patch.object(r.train, "cc", r.d.fp32_cc), torch.autocast(
                    "cuda", dtype=torch.float16
                ):
                    total, _ = r.train.forward_loss(
                        models, loss, o, s, (s > 0).float(), phase, self.args
                    )
                self.assertTrue(torch.isfinite(total))
                total.backward()
                for k in r.train.active_names(models, phase):
                    grads = [p.grad for p in models[k].parameters()]
                    self.assertTrue(
                        all(g is not None and torch.isfinite(g).all() for g in grads),
                        (arm, phase, k),
                    )
                if arm == "C3":
                    self.assertGreater(
                        models["encoder"].angles[-1].weight.grad.abs().sum().item(), 0
                    )
                if phase == 2:
                    self.assertEqual(loss.count, 1)

    def test_state(self):
        models = self.build("C3")
        opts = r.train.make_optimizers(models, self.args)
        sched = r.train.make_schedulers(opts, self.args)
        gen = torch.Generator().manual_seed(42)
        scaler = torch.amp.GradScaler("cuda", init_scale=1024.0)
        state = dict(
            args=vars(self.args),
            rng=r.d.capture(gen),
            scaler=scaler.state_dict(),
            optimizers={k: v.state_dict() for k, v in opts.items()},
            schedulers={k: v.state_dict() for k, v in sched.items()},
            **{v: models[k].state_dict() for k, v in r.KEYS.items()}
        )
        f = io.BytesIO()
        torch.save(state, f)
        f.seek(0)
        with torch.serialization.safe_globals([WindowsPath]):
            loaded = torch.load(f, map_location="cpu", weights_only=True)
        with torch.no_grad():
            models["encoder"].angles[-1].weight.fill_(1)
        gen.manual_seed(77)
        r.resume(loaded, models, opts, sched, scaler, gen)
        self.assertEqual(gen.initial_seed(), 42)
        self.assertEqual(models["encoder"].angles[-1].weight.abs().sum().item(), 0)
