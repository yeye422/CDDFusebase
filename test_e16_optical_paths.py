import unittest

import numpy as np
import torch

import run_e16_optical_paths as paths


class OpticalPaths(unittest.TestCase):
    def test_counterfactual(self):
        rng = np.random.default_rng(42)
        o = rng.integers(0, 256, (32, 32), dtype=np.uint8)
        s = rng.integers(0, 256, o.shape, dtype=np.uint8)
        s[:4] = 0
        mask = np.zeros_like(o, bool)
        mask[:16] = True
        dx = paths.probe(o, s, mask)
        self.assertIsNotNone(dx)
        self.assertFalse(dx[~mask].any())
        self.assertFalse(dx[s == 0].any())
        for x in (o, s):
            self.assertTrue(((x + 255 * dx >= 0) & (x + 255 * dx <= 255)).all())
        self.assertIsNone(paths.probe(o, s, mask & False))

    def test_signed_cancellation(self):
        dx = np.array([1.0, -2.0])
        for scale, c in [(-1.0, 1.0), (0.0, 0.0), (1.0, 0.0)]:
            row = paths.cancel(scale * dx, dx)
            self.assertAlmostEqual(row["cancellation"], c)
            self.assertAlmostEqual(row["logit_proj"], 1 + scale)
        row = paths.cancel(np.array([2.0, 1.0]), dx)
        self.assertAlmostEqual(row["residual_proj"], 0)
        self.assertAlmostEqual(row["logit_gain"], np.sqrt(2))

    def test_grouping(self):
        rs = {(k, "43"): dict(evidence=dict(S_near=1)) for k in paths.ARMS}
        self.assertIn("both_near", paths.groups("43", 0.93, rs))
        rs["D3", "43"]["evidence"]["S_near"] = 0
        self.assertNotIn("both_near", paths.groups("43", 0.93, rs))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA")
    @torch.inference_mode()
    def test_identical_inputs(self):
        # Swapping which identical source is perturbed must not change the
        # response of any feature stage when the skip is held fixed.
        paths.dom.configure()
        dev = paths.d.cuda_device("cuda")
        torch.manual_seed(42)
        net = paths.train.build_models(dev, "old_baseline")
        for m in net.values():
            m.eval().requires_grad_(False)
        x = torch.rand(1, 1, 16, 16, device=dev) * 0.5 + 0.25
        codes = [net["encoder"](x)[:2]] * 2
        sums = [z + z for z in codes[0]]
        fused = [net[k + "_fuse"](sums[j]) for j, k in enumerate(paths.ROUTES[:2])]
        ref = paths.stage.trace(net["decoder"], x, fused)
        col = np.full((16, 16, 3), 128, np.uint8)
        _, y = paths.a.compose_rgb_y(paths.d.quantize(ref["sigmoid"]), col)
        dx = np.random.default_rng(2).normal(0, 0.01, (16, 16))
        row = paths.run_probe(net, x, x, codes, sums, fused, ref, dx, col, y)
        for k in paths.LAYERS:
            self.assertAlmostEqual(row["joint_" + k + "_db"], 0, places=5)
        self.assertAlmostEqual(
            row["total_proj"],
            row["O_joint_proj"] + row["skip_only_proj"] + row["interaction_proj"],
            places=6,
        )
        self.assertAlmostEqual(row["residual_proj"] + 1, row["logit_proj"], places=6)


if __name__ == "__main__":
    unittest.main()
