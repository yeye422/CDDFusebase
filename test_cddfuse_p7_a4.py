"""P7 A4 contract tests, synthetic CUDA tensors only."""

import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

import run_cddfuse_p7_a4 as run
from cddfuse_p7 import P7
from cddfuse_p7_a4 import A4


class TestA4(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        run.checks.configure()
        cls.device = run.d.cuda_device("cuda")

    def setUp(self):
        torch.manual_seed(42)
        self.o, self.s = torch.rand(2, 1, 1, 32, 48, device=self.device)
        self.mask = (self.s > 0.1).float()
        self.model = A4().to(self.device)

    @torch.no_grad()
    def test_factor_combination(self):
        def init(model):
            torch.manual_seed(42)
            return model().to(self.device).eval()

        free = init(lambda: P7("A2"))
        bounded = init(lambda: P7("A5"))
        model = init(A4)
        torch.testing.assert_close(
            model.state_dict(), free.state_dict(), atol=0, rtol=0
        )
        self.assertEqual(sum(w.numel() for w in model.parameters()), 405636)
        hidden = {}

        def capture(name):
            def hook(module, args, result):
                hidden[name] = result

            return hook

        for name in ("brightness", "detail"):
            getattr(bounded, name).register_forward_hook(capture(name))
        for source in ("both", "optical", "sar"):
            for shift in ((0, 0), (0, 2)):
                args = (self.o, self.s, self.mask)
                bounded(*args, source=source, geometry_shift=shift)
                expected = F.pixel_shuffle(
                    free.free(
                        torch.cat([hidden["brightness"], hidden["detail"]], 1)
                    ).sigmoid(),
                    2,
                )
                actual = model(*args, source=source, geometry_shift=shift)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertFalse(torch.allclose(model(*args), free(*args)))

    @torch.no_grad()
    def test_masks(self):
        o, s, m = self.o, self.s, self.mask
        f = self.model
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

    def test_gradients(self):
        loss = run.d.FP32Losses().to(self.device)
        cfg = run.d.control.control_args()
        for phase in (1, 2):
            self.model.zero_grad(set_to_none=True)
            total, _ = run.base.objective(
                self.model, loss, self.o, self.s, self.mask, phase, cfg
            )
            self.assertTrue(total.isfinite())
            total.backward()
            modules = dict(self.model.named_children())
            run.checks.gradients(modules, modules)
            for name, layer in modules.items():
                self.assertGreater(
                    float(sum(w.grad.abs().sum() for w in layer.parameters())), 0, name
                )

    def test_common_finite_and_sign(self):
        def scores(x):
            return ([x] * len(run.d.METRICS), [], ())

        data = {
            k: [scores(x), scores(None if k == "A4" else 2 * x)]
            for k, x in zip(run.ARMS, [1, 2, 3, 6])
        }
        for row in run.interaction(data):
            self.assertEqual(row["n"], 1)
            self.assertEqual(row["interaction"], 2)
            self.assertIsNone(row["ci_low"])

    def test_mismatch_stops(self):
        for order, inputs in (("wrong", "i"), ("o", "wrong")):
            with self.assertRaises(ValueError):
                run.assert_match(dict(order=order, inputs=inputs), ["o", "i"])

    def test_cache_only_for_old_arms(self):
        # The first missing archive entry must fail before any new inference.
        with patch.object(run.base, "scene") as predict:
            with self.assertRaises(FileNotFoundError):
                run.collect(
                    run.ROOT,
                    None,
                    None,
                    None,
                    dict(ids=["missing"]),
                    "token",
                    archive=run.ARCHIVE,
                )
            predict.assert_not_called()


if __name__ == "__main__":
    unittest.main()
