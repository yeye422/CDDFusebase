"""Small synthetic controls for P5-B, without checkpoint loading."""

import unittest
import torch
import numpy as np
import run_cddfuse_base_p5b as b


class FrozenControls(unittest.TestCase):
    def test_blind_and_bounded(self):
        s = torch.full((1, 1, 19, 19), 0.25)
        changed = s.clone()
        changed[:, :, 8:11, 8:11] = 0.95
        mu, restored = b.context(changed)
        self.assertEqual(mu[0, 0, 9, 9], b.context(s)[0][0, 0, 9, 9])
        self.assertGreater(restored[0, 0, 9, 9], 0.25)
        self.assertLess(restored[0, 0, 9, 9], 0.95)
        s[:, :, 5:9, 3:9] = 0
        for v in (*b.context(s), b.gaussian(s, 0.85)):
            torch.testing.assert_close(v, s)

    def test_calibration(self):
        row = {str(g): 3 - g for g in b.GRID}
        row.update(A5=2.35, A4=0.05, scene="1")
        self.assertEqual(b.pick([row])["sigmas"], [0.65, 2.2])

    def test_factorial(self):
        enc = lambda s: (s, s * 2, None)
        models = dict(
            encoder=enc,
            base_fuse=lambda x: x,
            detail_fuse=lambda x: x,
            decoder=lambda o, base, detail: (base + detail, None),
        )
        s = torch.linspace(0.1, 0.9, 21 * 21).reshape(1, 1, 21, 21)
        s[:, :, 9, 9] = 0.95
        out = b.renderer(models, torch.zeros_like(s))(s, [0.85, 1.2])
        g = b.gaussian(s, 0.85)
        mu, r = b.context(s)
        for name, v in zip(
            b.ARMS,
            [
                3 * s,
                g + 2 * s,
                s + 2 * g,
                3 * g,
                mu + 2 * s,
                r + 2 * s,
                b.gaussian(s, 1.2) + 2 * s,
            ],
        ):
            np.testing.assert_allclose(out[name], b.a.array(v), atol=1e-6)

    def test_equal_smoothing(self):
        s = torch.ones(1, 1, 19, 19)
        models = dict(
            encoder=lambda x: (x, x, None),
            base_fuse=lambda x: x,
            detail_fuse=lambda x: x,
            decoder=lambda o, u, v: (u + v, None),
        )
        result = b.renderer(models, s)(s, [0.7, 0.7])
        np.testing.assert_array_equal(result["A1"], result["A1c"])
