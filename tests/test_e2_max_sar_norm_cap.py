import unittest

import torch

from run_e2_max_sar_norm_cap import CALIBRATION_COUNT, TARGETS, MaxSourceLoss, NormCap, cap_sar, threshold_summary
from run_e2_gradient_ownership import CONTROL, OwnershipLoss


class MaxNormCapTests(unittest.TestCase):
    def test_source_terms_recompose_the_original_max_loss(self):
        source = MaxSourceLoss()
        control = OwnershipLoss(CONTROL)
        generator = torch.Generator().manual_seed(42)
        optical, sar, fused = (torch.rand(1, 1, 10, 10, generator=generator) for _ in range(3))
        fused.requires_grad_()
        valid = torch.ones_like(sar)
        valid[..., :3] = 0
        actual = source.fusion(optical, sar, fused, valid, 10.)
        expected = control.fusion(optical, sar, fused, valid, 10.)
        for x, y in zip(actual, expected):
            torch.testing.assert_close(x, y, rtol=0, atol=0)
        split = sum(source.source_terms)
        torch.testing.assert_close(split, 10 * actual[2])
        split_grad, = torch.autograd.grad(split, fused, retain_graph=True)
        original_grad, = torch.autograd.grad(10 * actual[2], fused)
        torch.testing.assert_close(split_grad, original_grad)

    def test_sar_scaling_preserves_direction_and_applies_only_above_cap(self):
        optical, sar = torch.tensor([1., 0.]), torch.tensor([-3., 4.])
        adjust, stats = cap_sar(optical, sar, 2.5)
        torch.testing.assert_close(sar + adjust, sar / 2)
        self.assertAlmostEqual(stats[-2], 2.5)
        self.assertTrue(stats[-1])
        for first, second in ((optical, sar), (torch.zeros_like(sar), torch.zeros_like(sar))):
            correction, result = cap_sar(first, second, 6.)
            torch.testing.assert_close(correction, torch.zeros_like(sar))
            self.assertFalse(result[-1])
        correction, result = cap_sar(torch.zeros_like(sar), sar, 2.5)
        torch.testing.assert_close(sar + correction, torch.zeros_like(sar))
        self.assertTrue(result[-1])

    def test_group_apply_leaves_optical_and_other_loss_gradients_intact(self):
        slots = NormCap.__new__(NormCap)
        shared, decoder = (torch.nn.Parameter(torch.zeros(2)) for _ in TARGETS)
        slots.parameters, slots.sizes = (shared, decoder), [1, 1]
        slots.slots = ((torch.tensor([1., 0.]), torch.tensor([1., 0.])),
                       (torch.tensor([-3., 4.]), torch.tensor([0., 1.])))
        other = torch.tensor([.2, -.1])
        for i, param in enumerate(slots.parameters):
            param.grad = other + slots.slots[0][i] + slots.slots[1][i]
        slots.apply(dict.fromkeys(TARGETS, 2.5))
        torch.testing.assert_close(shared.grad, other + torch.tensor([-.5, 2.]))
        torch.testing.assert_close(decoder.grad, other + torch.tensor([1., 1.]))

    def test_group_calibration_uses_independent_fixed_medians(self):
        rows = [(str(i), name, 1., i + offset, 0., i + offset)
                for (name, offset) in zip(TARGETS, (1, 3)) for i in range(CALIBRATION_COUNT)]
        thresholds = threshold_summary(rows)
        self.assertEqual(thresholds, dict(zip(TARGETS, (16.5, 18.5))))


if __name__ == "__main__":
    unittest.main()
