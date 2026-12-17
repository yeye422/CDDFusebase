import unittest
from copy import deepcopy

import numpy as np
import torch

from cddfuse_bscr import BSCRDecoder
from net import Restormer_Decoder
from run_cddfuse_bscr_heads import decode, effects


class HeadTest(unittest.TestCase):
    @torch.inference_mode()
    def test_switches_match_explicit_zeroing(self):
        torch.manual_seed(42)
        dec = BSCRDecoder(Restormer_Decoder(), "R3").eval()
        for head in dec.heads:
            head[-1].weight.normal_(std=0.02)
        o = torch.rand(1, 1, 8, 11)
        u, v = torch.randn(2, 1, 64, 8, 11).unbind()
        results = decode(dec, o, u, v, check=True)
        self.assertEqual(set(decode(dec, o, u, v)), {"A0", "AB", "AD"})
        for k, off in {"A0": (0, 1), "AB": (1,), "AD": (0,), "ABD": ()}.items():
            model = deepcopy(dec)
            for j in off:
                model.heads[j][-1].weight.zero_()
            torch.testing.assert_close(results[k], model(o, u, v)[0], rtol=0, atol=0)
        torch.testing.assert_close(results["A0"], dec.original(o, u, v)[0])

    def test_marginal_effects(self):
        result = effects(np.array([[0, 1], [2, 3], [4, 5], [8, 7]], float))
        np.testing.assert_allclose(result["interaction"], [2, 0])
        np.testing.assert_allclose(result["base"], [3, 2])
        np.testing.assert_allclose(result["detail"], [5, 4])
        np.testing.assert_allclose(result["combined"], result["base"] + result["detail"])


if __name__ == "__main__":
    unittest.main()
