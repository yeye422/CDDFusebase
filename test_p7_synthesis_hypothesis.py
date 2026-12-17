"""P7 algebraic feasibility checks only. No data, checkpoints or optimization."""

import unittest
import torch
from torch.nn import functional as F


def split_pair(left, right):
    mean = (left + right) / 2
    room = torch.minimum(mean, 1 - mean)
    denominator = torch.where(room > 0, 2 * room, torch.ones_like(room))
    return mean, (left - right) / denominator


def expand_pair(mean, fraction):
    delta = torch.minimum(mean, 1 - mean) * fraction
    return mean + delta, mean - delta


def analyze(image):
    if image.shape[1] != 1 or any(n % 2 for n in image.shape[-2:]):
        raise ValueError("Expected even-sized single-channel images")
    a, b, c, d = F.pixel_unshuffle(image, 2).chunk(4, 1)
    top, x = split_pair(a, b)
    bottom, y = split_pair(c, d)
    dc, z = split_pair(top, bottom)
    return dc, torch.cat((z, x, y), 1)


def synthesize(dc, detail):
    z, x, y = detail.chunk(3, 1)
    top, bottom = expand_pair(dc, z)
    return F.pixel_shuffle(
        torch.cat((*expand_pair(top, x), *expand_pair(bottom, y)), 1), 2
    )


def capacity(mu, direction):
    pos = direction.amax(1, keepdim=True)
    neg = -direction.amin(1, keepdim=True)
    return torch.minimum((1 - mu) / pos.clamp_min(1e-8), mu / neg.clamp_min(1e-8))


def block_mean(shape):
    a, b, c, d = shape.chunk(4, 1)
    return ((a + d) + (b + c)) * 0.25


def symmetric(dc, shape, fraction):
    centered = shape - block_mean(shape)
    unit = centered / centered.abs().amax(1, keepdim=True).clamp_min(1e-8)
    return F.pixel_shuffle(dc + fraction * capacity(dc, unit) * unit, 2)


class TestP7(unittest.TestCase):
    def setUp(self):
        self.rng = torch.Generator().manual_seed(42)

    def test_inverse(self):
        bits = (
            torch.arange(16)[:, None]
            .bitwise_right_shift(torch.arange(4))
            .bitwise_and(1)
        )
        for image in (
            bits.reshape(16, 1, 2, 2).float(),
            torch.rand(4, 1, 30, 26, generator=self.rng),
        ):
            dc, q = analyze(image)
            torch.testing.assert_close(synthesize(dc, q), image, atol=3e-7, rtol=0)
            self.assertLessEqual(float(q.abs().max()), 1.000001)

    def test_independent_heads(self):
        dc = torch.rand(4, 1, 32, 32, generator=self.rng)
        q = (2 * torch.rand(4, 3, 32, 32, generator=self.rng) - 1).requires_grad_()
        y = synthesize(dc, q)
        self.assertTrue(bool(((y >= 0) & (y <= 1)).all()))
        avg = F.avg_pool2d(y, 2)
        torch.testing.assert_close(avg, dc, rtol=0, atol=2e-7)
        self.assertEqual(float(torch.autograd.grad(avg.sum(), q)[0].abs().max()), 0.0)
        torch.testing.assert_close(
            synthesize(dc, q * 0), dc.repeat_interleave(2, 2).repeat_interleave(2, 3)
        )

    def test_single_peak(self):
        dc = torch.tensor([0.25, 0.125, 0.0, 1.0]).view(-1, 1, 1, 1)
        q = torch.tensor([1.0, 1.0, 0.0]).view(1, 3, 1, 1).expand(4, -1, -1, -1)
        peaks = synthesize(dc, q)[:, 0, 0, 0]
        torch.testing.assert_close(peaks, torch.tensor([1.0, 0.5, 0.0, 1.0]))

    def test_axis_bias(self):
        # The same detail code under a changed mean is not transpose-equivariant.
        x = torch.tensor([[[[0.9, 0.5], [0.1, 0.1]]]])

        def out(x):
            mu, q = analyze(x)
            return synthesize(mu * 0.5, q)

        err = (out(x) - out(x.transpose(2, 3)).transpose(2, 3)).abs().max()
        print("transpose discrepancy (DN)", float(err) * 255)
        self.assertGreater(float(err), 1 / 255)

    def test_symmetric(self):
        x = torch.rand(4, 4, 16, 16, generator=self.rng)
        x[0, :, :2] = 0
        x[1, :, :2] = 1
        x[2, :, 0, 0] = torch.tensor([1.0, 0.0, 0.0, 0.0])
        mu = block_mean(x)
        v = x - mu
        amp = v.abs().amax(1, keepdim=True)
        unit = v / amp.clamp_min(1e-8)
        r = amp / capacity(mu, unit).clamp_min(1e-8)
        self.assertLessEqual(float(r.max()), 1.00001)
        torch.testing.assert_close(
            symmetric(mu, x, r), F.pixel_shuffle(x, 2), atol=5e-7, rtol=0
        )
        mu = mu * 0.5
        y = symmetric(mu, x, r)
        z = symmetric(mu, x[:, [0, 2, 1, 3]], r)
        torch.testing.assert_close(
            F.pixel_unshuffle(y, 2)[:, [0, 2, 1, 3]],
            F.pixel_unshuffle(z, 2),
            atol=5e-7,
            rtol=0,
        )
        torch.testing.assert_close(F.avg_pool2d(y, 2), mu, atol=5e-7, rtol=0)
        self.assertTrue(bool(((y >= -1e-6) & (y <= 1 + 1e-6)).all()))


if __name__ == "__main__":
    unittest.main()
