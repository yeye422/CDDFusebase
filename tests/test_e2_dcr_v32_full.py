"""P0-A regression tests for the full DCR-V3.2 implementation."""

import unittest

import torch

from e2_dcr_v32 import EPS, objective, relation
from e2_dcr_v32_calibration import weights_for
from e2_dcr_v32_full import (DETAIL_DIRECTION, FullDCRLoss, FullDCRV32, WINDOWS,
                             energy_interval, window_moments)
from e2_dcr_v32_full_calibration import CALIBRATION, OUTPUT, fit_thresholds


class TestFullDCR(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(42)

    def test_activity_interval_and_direction_conflict(self):
        a = torch.cat((torch.zeros(1), torch.logspace(-12, 4, 50)))
        lo, hi, _ = energy_interval(a[:, None], a, .05)
        self.assertTrue((lo <= hi).all())
        b, h, ref = energy_interval(torch.tensor(.01), torch.tensor(0.), .05)
        self.assertTrue(b < .001 and h > .01 and ref < .001)
        f, o, s = (torch.tensor(x).reshape(1, 1, 1, 2) for x in ([1., 1.5], [1., 0.], [-1., 2.]))
        values = torch.cat((f, o, s), dim=1)
        mask = torch.ones_like(f, dtype=torch.bool)
        _, diagnostic = FullDCRLoss((.05, .05, .05)).detail_loss(values, mask, 2, True)
        self.assertEqual(diagnostic["amp_active"].item(), 0.)
        self.assertEqual(diagnostic["env_active"].item(), 0.)
        self.assertEqual(diagnostic["anchor_O"].item(), 1.)
        self.assertEqual(diagnostic["direction_active"].item(), 1.)
        _, power, cross, eligible = window_moments(values, mask, WINDOWS[2], centered=False)
        direction, _, _ = relation(power, cross, eligible, .05, .85)
        term, _ = FullDCRLoss((.05, .05, .05)).detail_loss(values, mask, 2, True)
        torch.testing.assert_close(term, direction.mean() * DETAIL_DIRECTION)

    def test_masking_and_optical_fallback(self):
        loss = FullDCRLoss((.02, .03, .04))
        clean = torch.rand(3, 1, 21, 23)
        mask = torch.ones_like(clean[:1], dtype=torch.bool)
        mask[..., 4:14, 5:15] = False
        changed = torch.where(mask, clean, torch.randn_like(clean))
        values, grads = [], []
        for inputs in (clean, changed):
            f = inputs[:1].detach().requires_grad_()
            losses, _ = loss(f, inputs[1:2], inputs[2:], mask)
            valid_loss = sum(v for key, v in losses.items() if key != "L_invalid")
            values.append(valid_loss)
            grads.append(torch.autograd.grad(valid_loss, f)[0])
        torch.testing.assert_close(*values, atol=1e-7, rtol=0.)
        torch.testing.assert_close(*grads, atol=1e-7, rtol=0.)
        self.assertTrue((grads[0][~mask] == 0).all())
        o, s = clean[1:2], clean[2:]
        f = o.clone().requires_grad_()
        self.assertEqual(loss(f, o, s, mask)[0]["L_invalid"].item(), 0.)
        self.assertGreater(loss(f + .2, o, s, mask)[0]["L_invalid"].item(), 0.)
        empty = objective(loss(f, o, s, torch.zeros_like(mask))[0], dict(lambda_D=1., lambda_R=1.))
        self.assertEqual(empty.item(), 0.)
        self.assertTrue((torch.autograd.grad(empty, f)[0] == 0).all())

    def test_feature_widths_and_feedback_paths(self):
        model = FullDCRV32()
        inputs = torch.rand(1, 1, 31, 35)
        mask = torch.ones_like(inputs, dtype=torch.bool)
        mask[..., :4, :4] = False
        raw, bands = model(inputs, inputs.flip(-1), mask)
        self.assertEqual(tuple(raw.shape[-2:]), (31, 35))
        self.assertEqual([p.out_channels for p in model.base_projection], [16, 32, 64])
        self.assertEqual([p.out_channels for p in model.detail_projection], [16, 32, 64])
        self.assertEqual(tuple(bands.base.shape[-2:]), (8, 9))
        fine_readout = bands.r0[..., 4:-4, 4:-4].square().mean()
        paths = (model.detail_feedback[-1].weight, model.base_relation.weight, model.middle.join.weight)
        gradients = torch.autograd.grad(fine_readout, paths, retain_graph=True)
        self.assertTrue(all(g.isfinite().all() and g.abs().sum() > 0 for g in gradients))
        losses, diagnostics = FullDCRLoss((.02, .03, .04))(raw, inputs, inputs.flip(-1), mask, bands, diagnostics=True)
        self.assertTrue({"E_B", "E_1", "E_0"} <= diagnostics.keys())
        total = objective(losses, dict(lambda_D=.7, lambda_R=1.))
        total.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        self.assertTrue(grads and all(g.isfinite().all() for g in grads))

    def test_activity_fitting_and_shared_weights(self):
        o = torch.rand(1, 1, 31, 35)
        s = torch.rand_like(o)
        mask = torch.ones_like(o)
        p = [(o, s, mask, ("synthetic",))]
        taus = fit_thresholds(p, torch.device("cpu"))
        scaled = fit_thresholds([(o * .5, s * .5, mask, ("synthetic",))], torch.device("cpu"))
        self.assertEqual(len(taus), 3)
        self.assertTrue(all(tau > EPS for tau in taus))
        torch.testing.assert_close(torch.tensor(scaled), .5 * torch.tensor(taus), atol=1e-6, rtol=1e-5)
        calibration = dict(weights=dict(lambda_D=.8, lambda_R=.2))
        self.assertEqual(weights_for("DCR-J", calibration), weights_for("E2-J", calibration))
        self.assertEqual(CALIBRATION.parent.name, "e2_dcr_v32_full")
        self.assertEqual(OUTPUT.name, "e2_dcr_v32_full")


if __name__ == "__main__":
    unittest.main()
