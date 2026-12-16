"""P6-A2 numerical regressions. Synthetic inputs and one scene, no optimizer step."""

import io
import json
from copy import copy
from pathlib import WindowsPath
from unittest import TestCase
from unittest.mock import patch

import torch
import run_cddfuse_p6a2 as r


class EpochLog(TestCase):
    def test_window_and_epoch_metadata(self):
        stream = io.StringIO()
        windows = []
        for i in range(128):
            record = dict(
                step=i + 1,
                scenes=[str(i * 8 + j) for j in range(8)],
                grad_l2={"encoder": 0.1},
                update_l2={"encoder": 0.001},
            )
            r.write_window(stream, record)
            windows.append(record)
        self.assertEqual(
            [json.loads(line) for line in stream.getvalue().splitlines()], windows
        )
        log = WindowsPath("e1_test")
        stats = r.finish_stats(dict(loss=1.0, optimizer_steps=128), windows, log)
        self.assertEqual(
            stats["sample_order"], r.a.digest([w["scenes"] for w in windows])
        )
        self.assertEqual(stats["window_log"], "e1_test.jsonl")
        with self.assertRaises(FloatingPointError):
            r.finish_stats(dict(loss=float("inf")), windows, log)
        with self.assertRaises(ValueError):
            r.write_window(stream, dict(loss=float("nan")))


class StablePilot(TestCase):
    @classmethod
    def setUpClass(cls):
        r.configure()
        cls.device = r.d.cuda_device("cuda")
        cls.args, _, cls.m, cls.spec = r.protocol(cls.device)

    def test_locked_protocol(self):
        old = r.p.read(r.OLD)
        self.assertFalse(self.args.amp)
        self.assertEqual(dict(self.spec["training"], amp=True), old["training"])
        self.assertEqual(self.spec["pilot"], old["pilot"])
        self.assertEqual(self.spec["train_ids"], old["train_ids"])
        self.assertFalse(torch.backends.cuda.matmul.allow_tf32)
        self.assertFalse(torch.backends.cudnn.allow_tf32)

    def test_legacy_on_normal_features(self):
        x, y = (
            torch.randn(2, 2, 64, 16, 16, device=self.device).requires_grad_().unbind()
        )
        u = r.d.fp32_cc(x, y)
        v = r.stable_cc(x, y)
        torch.testing.assert_close(u, v, rtol=1e-5, atol=1e-7)
        torch.testing.assert_close(
            torch.autograd.grad(u, (x, y)),
            torch.autograd.grad(v, (x, y)),
            rtol=1e-4,
            atol=1e-8,
        )

    def test_zero_variance(self):
        x = torch.randn(1, 4, 8, 8, device=self.device)
        y = x.clone()
        x[:, 0] = 0
        y[:, 1] = 0.5
        x[:, 2] *= 1e-9
        x.requires_grad_()
        y.requires_grad_()
        old = torch.autograd.grad(r.d.fp32_cc(x, y), x)[0]
        self.assertFalse(torch.isfinite(old).all())
        counts = []
        z = r.stable_cc(x, y, counts)
        self.assertAlmostEqual(float(z), 0.25, places=5)
        self.assertEqual(counts[0].tolist(), [0.75, 0.5])
        for grad in torch.autograd.grad(z, (x, y)):
            self.assertTrue(torch.isfinite(grad).all())
            self.assertEqual(int(grad[:, :3].count_nonzero()), 0)
        empty = torch.zeros_like(x, requires_grad=True)
        self.assertEqual(
            int(
                torch.autograd.grad(r.stable_cc(empty, empty), empty)[0].count_nonzero()
            ),
            0,
        )

    def test_failure_guards(self):
        layer = torch.nn.Linear(4, 2, bias=False).to(self.device)
        models = {"detail_fuse": layer}
        active = tuple(models)
        with self.assertRaises(RuntimeError):
            r.gradients(models, active)
        layer.weight.grad = torch.zeros_like(layer.weight)
        with self.assertRaises(FloatingPointError):
            r.clip_checked(models, active, 0.01)
        layer.weight.grad.fill_(float("nan"))
        with self.assertRaisesRegex(FloatingPointError, "detail_fuse.weight"):
            r.gradients(models, active)
        snap = r.snapshot_params(models, active)
        with self.assertRaises(FloatingPointError):
            r.updates(models, snap)
        snap["detail_fuse"]["weight"] += 0.01
        self.assertGreater(r.updates(models, snap)["detail_fuse"], 0)
        with self.assertRaises(ValueError):
            r.verify(dict(scaler={"scale": 1e-26}))

    def test_rank_and_dead_channels(self):
        mask = torch.ones(1, 1, 8, 8, device=self.device)
        z = torch.ones(1, 64, 8, 8, device=self.device)
        z[:, :16] = 0
        v = r.code_stats((z, z), mask)
        self.assertEqual(v["o_common_dead_fraction"], 0.5)
        self.assertEqual(v["s_common_low_std_fraction"], 1.0)
        self.assertEqual(v["o_common_centered_rank"], 0.0)

    def test_fp32_graph(self):
        r.train.seed_everything(42)
        models = r.pilot.build(self.device)
        args = copy(self.args)
        _, _, _, (o, s) = r.d.source_pair(r.p.image_pair(self.m, "4666"), self.device)
        grads = []
        for arm, phase in [("shared", 1), ("J2", 2), ("J3", 2)]:
            for model in models.values():
                model.zero_grad(set_to_none=True)
            args.run_name = arm
            active = r.check_modes(models, phase)
            r.train.set_train_mode(models, True, active)
            loss = (
                r.d.FP32Losses() if phase == 1 else r.exp.exp.AblationLoss("R5")
            ).to(self.device)
            with patch.object(r.d, "fp32_cc", r.stable_cc):
                total, parts = r.pilot.forward_loss(
                    models, loss, o, s, (s > 0).float(), phase, args
                )
            r.check_tensor_list(dict(loss=total, **parts), "forward")
            (total / 8).backward()
            r.gradients(models, active)
            norms = r.clip_checked(models, active, 0.01)
            self.assertTrue(all(value > 0 for value in norms.values()))
            if phase == 2:
                self.assertEqual(loss.count, 1)
                grads.append(
                    torch.cat(
                        [w.grad.flatten() for w in models["detail_fuse"].parameters()]
                    ).clone()
                )
            print(arm, "gradient norms", norms)
        self.assertGreater(float((grads[0] - grads[1]).norm()), 0)

    def test_resume_without_scaler(self):
        models = r.pilot.build(self.device)
        opts = r.train.make_optimizers(models, self.args)
        sched = r.train.make_schedulers(opts, self.args)
        gen = torch.Generator().manual_seed(42)
        state = dict(
            args=vars(self.args),
            rng=r.d.capture(gen),
            optimizers={k: v.state_dict() for k, v in opts.items()},
            schedulers={k: v.state_dict() for k, v in sched.items()},
            **{v: models[k].state_dict() for k, v in r.KEYS.items()}
        )
        buf = io.BytesIO()
        torch.save(state, buf)
        buf.seek(0)
        with torch.serialization.safe_globals([WindowsPath]):
            saved = torch.load(buf, map_location="cpu", weights_only=True)
        gen.manual_seed(100)
        r.restore(saved, models, opts, sched, gen)
        self.assertEqual(gen.initial_seed(), 42)
        self.assertFalse(any(v["changed"] for v in r.distance(state, saved).values()))
