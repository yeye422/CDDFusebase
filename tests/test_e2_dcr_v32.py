"""Synthetic P0-A tests. These tests never read QXS images or train a model."""

import unittest

import torch

from e2_dcr_v32 import (DCRLoss, DCRV32, ETA, LaplacianPyramid, direction_weights, energy_interval,
                       moments, objective, relation)


class DCRP0Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(42)

    def test_pyramid_identity_and_compensation(self):
        p = LaplacianPyramid()
        x = torch.randn(2, 1, 31, 34)
        mask = torch.rand_like(x) > .25
        for current in (torch.ones_like(mask), mask):
            bands, masks = p.decompose(x, current)
            f1, rebuilt = p.reconstruct(bands, masks)
            self.assertLessEqual((rebuilt - torch.where(current, x, 0.)).abs().max().item(), 1e-6)
            self.assertGreater((p.down(bands.r0, masks[0])[0]).abs().mean().item(), 0.)
            du = p.down(p.up(f1, masks[1], masks[0]), masks[0])[0]
            rhs = f1 - du
            torch.testing.assert_close(p.down(bands.r0, masks[0])[0], rhs, atol=1e-6, rtol=0.)

    def test_energy_interval_order(self):
        strengths = torch.cat((torch.zeros(1), torch.logspace(-14, 14, 71)))
        lo, hi, _ = energy_interval(strengths[:, None], strengths)
        self.assertTrue((lo <= hi).all())
        # Analytically: 0.75 max(a,b) <= max(a,b) <= hypot(a,b) for all a,b >= 0.

    def test_direction_weight_boundaries(self):
        zero, large = torch.tensor(0.), torch.tensor(10.)
        wo, ws, gate = direction_weights(zero, zero, .05)
        self.assertEqual((wo.item(), ws.item(), gate.item()), (.5, .5, 0.))
        wo, ws, gate = direction_weights(zero, large, .05)
        self.assertEqual((wo.item(), ws.item()), (0., 1.))
        self.assertGreater(gate, .999)
        a = torch.logspace(-1, 2, 30)
        wo, ws, _ = direction_weights(a[:, None], a, .05)
        for w in (wo, ws):
            self.assertTrue(((w >= .35) & (w <= .65)).all())
        torch.testing.assert_close(wo + ws, torch.ones_like(wo))

    def test_silent_and_zero_variance_gradients(self):
        f = torch.full((1, 1, 15, 17), .5, requires_grad=True)
        s = torch.zeros_like(f)
        mask = torch.ones_like(f, dtype=torch.bool)
        _, squares, crosses, eligible = moments(f, s, s, mask, centered=False)
        loss, _, _ = relation(squares, crosses, eligible, .05, ETA)
        self.assertTrue((loss == 0).all())
        losses, _ = DCRLoss()(f, s + .5, s + .5, mask)
        total = objective(losses, dict(lambda_D=1., lambda_R=1.))
        self.assertTrue(total.isfinite())
        total.backward()
        self.assertTrue(f.grad.isfinite().all())

    def test_inactive_and_mask_invariance(self):
        loss_fn = DCRLoss()
        clean = torch.rand(3, 1, 35, 33)
        mask = torch.ones_like(clean[:1], dtype=torch.bool)
        mask[..., 4:19, 8:24] = False
        changed = torch.where(mask, clean, torch.randn_like(clean) * 20.)
        values, gradients = [], []
        for triplet in (clean, changed):
            f = triplet[:1].clone().requires_grad_()
            losses, _ = loss_fn(f, triplet[1:2], triplet[2:], mask)
            valid_losses = torch.stack([v for k, v in losses.items() if k != "L_invalid"])
            values.append(valid_losses)
            gradients.append(torch.autograd.grad(valid_losses.sum(), f)[0])
        torch.testing.assert_close(*values, atol=1e-7, rtol=0.)
        torch.testing.assert_close(*gradients, atol=1e-7, rtol=0.)
        self.assertTrue((gradients[0][~mask] == 0).all())
        f = clean[:1].clone().requires_grad_()
        losses, _ = loss_fn(f, clean[1:2], clean[2:], torch.zeros_like(mask))
        total = objective(losses, dict(lambda_D=1., lambda_R=1.))
        self.assertEqual(total.item(), 0.)
        self.assertTrue((torch.autograd.grad(total, f)[0] == 0).all())

    def test_moderate_antiphase_and_optical_fallback(self):
        o = torch.tensor([1., 0.]).view(1, 1, 1, 2)
        s = torch.tensor([-.5, .8660254]).view_as(o)
        mask = torch.ones_like(o, dtype=torch.bool)

        def check(f, optical, sar):
            _, squares, crosses, eligible = moments(f, optical, sar, mask, centered=False)
            return relation(squares, crosses, eligible, .05, ETA)

        loss, beta, anchor = check(o, o, s)
        self.assertTrue((beta == 1).all() and anchor.all() and (loss == 0).all())
        self.assertGreater(check(o + s, o, s)[0].mean().item(), .01)
        loss, beta, anchor = check(-o, o, -8. * o)
        self.assertTrue((beta == 1).all() and (~anchor).all() and (loss == 0).all())

    def test_joint_feasibility_counterexample(self):
        # O=(1,0), S=(-1,2). The optical anchor wins and beta=1.
        # With envelope and lower energy bound satisfied, cos(F,O) <= 1 / (0.75 sqrt(5)).
        optical = torch.tensor([[[[1., 0.]]]])
        sar = torch.tensor([[[[-1., 2.]]]])
        fused = torch.tensor([[[[1., 1.5]]]])
        mask = torch.ones_like(fused, dtype=torch.bool)
        _, diag = DCRLoss.detail_loss(torch.cat((fused, optical, sar), 1), mask, .05, True)
        self.assertEqual(diag["env_active"].item(), 0.)
        self.assertEqual(diag["amp_active"].item(), 0.)
        self.assertEqual(diag["anchor_O"].item(), 1.)
        self.assertEqual(diag["direction_active"].item(), 1.)
        self.assertLess(1. / (.75 * 5**.5), ETA)

    def test_equal_category_calibration_and_identical_arm_weights(self):
        from e2_dcr_v32_calibration import CATEGORIES, summarize_calibration, weights_for

        rows = {name: [
            dict(scene_id="a", norms=dict(L_B=float(index), L_D=1., L_sat=2.)),
            dict(scene_id="b", norms=dict(L_B=1., L_D=0., L_sat=1e-14)),
        ] for index, name in enumerate(CATEGORIES, 1)}
        weights, stats = summarize_calibration(rows)
        self.assertEqual(weights, dict(lambda_D=1.25, lambda_R=.625))
        self.assertTrue(all(value["L_D"]["skipped"] == 1 for value in stats.values()))
        self.assertEqual(weights_for("E2-J", dict(weights=weights)), weights_for("DCR-J", dict(weights=weights)))

    def test_components_and_model_gradients(self):
        model = DCRV32()
        mask = torch.ones(1, 1, 32, 34, dtype=torch.bool)
        mask[..., :2, :] = False
        o = torch.rand(mask.shape)
        s = torch.rand(mask.shape)
        raw, bands = model(torch.where(mask, o, 0.), torch.where(mask, s, 0.), mask)
        losses, stats = DCRLoss()(raw, o, s, mask, bands, diagnostics=True)
        self.assertTrue({"E_B", "E_1", "E_0"} <= stats.keys())
        for loss in losses.values():
            grad, = torch.autograd.grad(loss, raw, retain_graph=True, allow_unused=True)
            self.assertIsNotNone(grad)
            self.assertTrue(grad.isfinite().all())
        objective(losses, dict(lambda_D=1., lambda_R=1.)).backward()
        for stage in (model.mfo, model.bsc, model.cdf1, model.cdf0, model.lwpd):
            grads = [p.grad for p in stage.parameters() if p.grad is not None]
            self.assertTrue(grads and all(g.isfinite().all() for g in grads))
            self.assertTrue(any(torch.count_nonzero(g) for g in grads))


if __name__ == "__main__":
    unittest.main()
