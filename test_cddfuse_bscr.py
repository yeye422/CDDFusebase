import unittest

import torch

from cddfuse_bscr import ARMS, BSCRDecoder
from net import Restormer_Decoder


class ReadoutTest(unittest.TestCase):
    def test_controls(self):
        for arm in ARMS:
            with self.subTest(arm=arm):
                torch.manual_seed(42)
                original = Restormer_Decoder()
                model = BSCRDecoder(original, arm)
                extra = [p for n, p in model.named_parameters()
                         if not n.startswith("original.")]
                self.assertEqual(sum(p.numel() for p in extra),
                                 2 if arm == "R1" else 18720)
                b, d = torch.randn(2, 1, 64, 9, 11).unbind()
                for skip in (None, torch.rand(1, 1, 9, 11)):
                    with torch.no_grad():
                        torch.testing.assert_close(model(skip, b, d), original(skip, b, d),
                                                   rtol=0, atol=0)
                model(skip, b, d)[0].mean().backward()
                if arm == "R1":
                    self.assertTrue(model.log_scale.grad.ne(0).all())
                    continue
                for head in model.heads:
                    self.assertTrue(head[-1].weight.grad.any())
                    self.assertFalse(head[0].weight.grad.any())
                    with torch.no_grad():
                        head[-1].weight.fill_(0.01)
                model.zero_grad()
                model(skip, b, d)[0].mean().backward()
                for p in extra:
                    self.assertTrue(torch.isfinite(p.grad).all() and p.grad.any())
                z = torch.zeros_like(b)
                x, y = model.inputs(b, d, z)
                if arm == "R2":
                    self.assertIs(x, z)
                    self.assertIs(y, z)
                elif arm == "R3":
                    self.assertIs(x, b)
                    self.assertIs(y, d)
                else:
                    for i, t in enumerate((x, y)):
                        torch.testing.assert_close(t[:, :32], b[:, i::2])
                        torch.testing.assert_close(t[:, 32:], d[:, i::2])


if __name__ == "__main__":
    unittest.main()
