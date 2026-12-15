import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import run_cddfuse_factor_p4d as d


class FactorTest(unittest.TestCase):
    def setUp(self):
        gen = torch.Generator().manual_seed(73)
        self.opt, self.sar = [
            torch.randint(1, 256, (1, 1, 48, 48), generator=gen).float() / 255
            for _ in range(2)
        ]
        self.y = torch.rand((1, 1, 48, 48), generator=gen, requires_grad=True)
        self.loss = d.FP32Losses()

    def test_all_norms_and_terms(self):
        for arm, letters in d.ARMS.items():
            value, _, stats = d.compute_loss(
                self.opt, self.sar, self.y, self.sar > 0, self.loss, arm
            )
            grad = torch.autograd.grad(value, self.y)[0]
            torch.testing.assert_close(
                d.probe.rms(grad), stats["ref_rms"], rtol=1e-5, atol=1e-9
            )
            for letter in d.TERMS:
                self.assertEqual("weight_" + letter in stats, letter in letters)
            self.assertTrue(all(not v.requires_grad for v in stats.values()))

    def test_p4_directions(self):
        valid, zones, _, _ = d.p.evidence(
            *[(x[0, 0] * 255).round().byte().numpy() for x in (self.opt, self.sar)]
        )
        masks = {
            k: torch.as_tensor(v)[None, None]
            for k, v in dict(valid=valid, **zones).items()
        }
        t = d.probe.targets(self.opt, self.sar, self.loss, masks)
        vec, _, _ = d.probe.objective_vectors(self.y, t, self.loss, self.opt, self.sar)
        unit = lambda x: x / d.probe.rms(x)
        for arm, structure in [("D0", vec["G"]), ("D7", vec["L4"] - vec["I"])]:
            loss, _, _ = d.compute_loss(
                self.opt, self.sar, self.y, self.sar > 0, self.loss, arm
            )
            actual = torch.autograd.grad(loss, self.y)[0]
            torch.testing.assert_close(
                unit(actual),
                unit(unit(vec["I"]) + unit(structure)),
                atol=1e-5,
                rtol=1e-5,
            )

    def test_flat_invalid(self):
        z = torch.zeros_like(self.opt)
        y = z.clone().requires_grad_()
        val, _, _ = d.compute_loss(z, z, y, z, self.loss, "D7")
        self.assertTrue(torch.isfinite(torch.autograd.grad(val, y)[0]).all())

    def test_main_and_interaction(self):
        self.assertEqual(len(set(d.ARMS.values())), 8)
        vals = []
        for active in d.ARMS.values():
            o, di, p = [1 if k in active else -1 for k in "ODP"]
            vals.append(4 + o + 2 * di - 3 * p + 4 * o * di - 5 * o * di * p)
        result = dict(d.effects(np.array(vals)[:, None, None]))
        self.assertEqual(
            {k: v.item() for k, v in result.items()},
            dict(O=2, D=4, P=-6, OD=8, OP=0, DP=0, ODP=-10),
        )

    def test_common_metrics(self):
        out = {k: [([float(j)] * 14, [], ()) for j in range(3)] for k in d.ARMS}
        col = d.METRICS.index("MS_SSIM")
        out["D6"][0][0][col] = float("nan")
        with patch.object(d, "rows") as save:
            d.factor_report(Path("mock"), ["1", "2", "15001"], out)
        vals = {x[2]: x[3] for x in save.call_args_list[0].args[2] if x[0] == "all"}
        self.assertEqual(vals["MS_SSIM"], 2)
        self.assertEqual(vals["VIF"], 3)


if __name__ == "__main__":
    unittest.main()
