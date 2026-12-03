import unittest

import torch

from direct_fusion import DirectFusionCDDFuse
from e2_scfr import SCFR
from e2_scfr_diagnostics import counterfactuals, logit_parts, shared_parameters
from e2_scfr_loss import SourceRecovery
from e2_scfr_projection import conditional_features


class TestSCFR(unittest.TestCase):
    def test_projection_is_finite_and_symmetric_on_flat_or_identical_features(self):
        signal = torch.randn(1, 2, 8, 8, generator=torch.Generator().manual_seed(42), requires_grad=True)
        for other in (signal.detach().clone(), torch.zeros_like(signal)):
            vo, vs, ro, rs = conditional_features(signal, other)
            reverse = conditional_features(other, signal)
            torch.testing.assert_close(vo, reverse[1])
            torch.testing.assert_close(vs, reverse[0])
            torch.testing.assert_close(ro, reverse[3])
            torch.testing.assert_close(rs, reverse[2])
            self.assertTrue(torch.stack((vo, vs, ro, rs)).isfinite().all())
            grad, = torch.autograd.grad(ro.square().mean(), signal)
            self.assertTrue(grad.isfinite().all())
        self.assertLess(conditional_features(signal, signal)[2].abs().max().item(), .003)

    def test_backbone_inheritance_shapes_and_direct_logit_decomposition(self):
        baseline = DirectFusionCDDFuse("lwpd_e2").eval()
        original = {name: value.clone() for name, value in baseline.state_dict().items()}
        model = SCFR(baseline).eval()
        for name, value in model.e2.state_dict().items():
            self.assertTrue(torch.equal(value, original[name]), name)
        self.assertEqual(sum(p.numel() for p in model.parameters()) - sum(p.numel() for p in baseline.parameters()), 16320)
        self.assertTrue(model.side_head.ne(0).any())
        optical, sar = torch.rand(2, 1, 1, 24, 24, generator=torch.Generator().manual_seed(19))
        with torch.no_grad():
            fused, features = model(optical, sar, return_features=True)
            self.assertEqual(features.shape, (1, 96, 24, 24))
            self.assertEqual(fused.shape, optical.shape)
            self.assertTrue(fused.isfinite().all())
            self.assertTrue(((0 <= fused) & (fused <= 1)).all())
            images, (optical_logit, context_logit, sar_logit) = counterfactuals(model, features)
            torch.testing.assert_close(images["normal"], fused)
            torch.testing.assert_close(images["remove_O"], (context_logit + sar_logit).sigmoid())
            torch.testing.assert_close(images["remove_S"], (optical_logit + context_logit).sigmoid())
            streams = model.streams(optical, sar)
            torch.testing.assert_close(logit_parts(model, streams)[1].sigmoid(), baseline(optical, sar))

    def test_recovery_masks_invalid_values_and_detaches_target(self):
        rng = torch.Generator().manual_seed(84)
        optical, sar = torch.rand(2, 1, 1, 32, 32, generator=rng).requires_grad_().unbind()
        features = torch.rand(1, 96, 32, 32, generator=rng, requires_grad=True)
        valid = torch.rand(1, 1, 32, 32, generator=rng) > .2
        recovery = SourceRecovery()
        self.assertEqual(sum(p.numel() for p in recovery.parameters()), 132)
        losses = recovery(features, optical, sar, valid)
        changed = recovery(features, optical.masked_fill(~valid, 99), sar.masked_fill(~valid, -99), valid)
        for actual, expected in zip(changed, losses):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        grad, grad_o, grad_s = torch.autograd.grad(sum(losses), (features, optical, sar), allow_unused=True)
        self.assertTrue(grad.isfinite().all())
        self.assertIsNone(grad_o)
        self.assertIsNone(grad_s)
        empty = recovery(features, optical, sar, torch.zeros_like(valid))
        grad, = torch.autograd.grad(sum(empty), features)
        self.assertEqual(sum(value.item() for value in empty), 0.)
        self.assertEqual(grad.abs().sum().item(), 0.)

    def test_new_paths_receive_output_and_recovery_gradients(self):
        rng = torch.Generator().manual_seed(139)
        model = SCFR()
        recovery = SourceRecovery()
        optical, sar = torch.rand(2, 1, 1, 24, 24, generator=rng)
        fused, features = model(optical, sar, return_features=True)
        params = shared_parameters(model)
        for objective in (fused.mean(), *recovery(features, optical, sar, torch.ones_like(sar))):
            gradients = torch.autograd.grad(objective, params, retain_graph=True)
            self.assertTrue(all(g.isfinite().all() and g.abs().sum() > 0 for g in gradients))
        head_grad, = torch.autograd.grad(fused.mean(), model.side_head)
        self.assertTrue(all(chunk.abs().sum() > 0 for chunk in head_grad.chunk(2, dim=1)))


if __name__ == "__main__":
    unittest.main()
