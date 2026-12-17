import unittest
from unittest.mock import patch
import numpy as np
import torch

import run_bscr_d3 as short
import run_c0_d3_full as full


class D3Runs(unittest.TestCase):
    def test_differences(self):
        z = np.array([[2, 3, 4, 5, 6, 7, 9, 11, 12, 16]], float).T
        effects = {(g, k): v.item() for g, k, v in short.deltas(z)}
        self.assertEqual(effects["interaction", "ABD"], 5)
        self.assertEqual(effects["D3", "combined"], 7)
        self.assertEqual(effects["D3", "interaction"], 2)
        self.assertEqual(effects["D3", "base"] + effects["D3", "detail"], 7)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA")
    def test_d3_value_and_vjp(self):
        torch.manual_seed(42)
        loss = full.D3Loss().cuda()
        o, s, y = torch.rand(3, 1, 1, 32, 32, device="cuda").unbind()
        s = s.clone()
        s[..., 0, :] = 0
        mask = (s > 0).float()
        for z in (y, o, s):
            z = z.detach().clone().requires_grad_(True)
            ref, _, _ = full.d3.components("D3", o, s, z, mask, loss, None)
            with torch.autocast("cuda"):
                value = loss.fusion_old(o, s, z, mask, 10)[0]
            torch.testing.assert_close(value, ref, atol=0, rtol=0)
            torch.testing.assert_close(
                torch.autograd.grad(value, z)[0],
                torch.autograd.grad(ref, z)[0],
                atol=0,
                rtol=0,
            )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA")
    def test_forward_paths_no_update(self):
        device = torch.device("cuda")
        args = full.d.control.control_args()
        loss = full.D3Loss().to(device)
        o, s = torch.rand(2, 1, 1, 32, 32, device=device).unbind()
        mask = torch.ones_like(s)
        models = full.train.build_models(device, args.variant)
        with torch.no_grad(), torch.autocast("cuda"), patch.object(
            full.train, "cc", full.fp32_cc
        ):
            for phase in (1, 2):
                value, parts = full.train.forward_loss(
                    models, loss, o, s, mask, phase, args
                )
                self.assertTrue(torch.isfinite(value))
                self.assertEqual("fusion" in parts, phase == 2)
        short.pilot.wrap(models, "R3", device)
        with patch.object(short.b, "forward", short.forward):
            value, stats = short.b.forward(models, "R3", o, s, mask, loss, True)
        self.assertTrue(torch.isfinite(value))
        self.assertAlmostEqual(float(stats["interval_alpha"]), 0.8662, places=5)
        self.assertIn("decoder_candidate", stats)
        self.assertIn("match_error", stats)


if __name__ == "__main__":
    unittest.main()
