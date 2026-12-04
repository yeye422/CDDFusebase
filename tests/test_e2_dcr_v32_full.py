"""P0-A regression tests for the full DCR-V3.2 implementation."""

import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from e2_dcr_v32 import EPS, objective, relation
from e2_dcr_v32_calibration import weights_for
from e2_dcr_v32_full import (DETAIL_DIRECTION, FullDCRLoss, FullDCRV32, WINDOWS, base_relation_loss,
                             coarse_features, energy_interval, window_moments)
from e2_dcr_v32_full_calibration import CALIBRATION, CATEGORIES, OUTPUT, fit_thresholds, predict, summarize_calibration
from e2_dcr_v32_full_evaluation import (METRICS, PAIR_FIELDS, baseline_coverage, compose_output, fixed_ms_trend,
                                       variance_preserving_base)
from run_e2_dcr_v32_full import rate_multiplier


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
        invalid_loss = loss(f + .2, o, s, mask)[0]["L_invalid"]
        self.assertEqual(invalid_loss.item(), 0.)
        self.assertTrue((torch.autograd.grad(invalid_loss, f)[0] == 0).all())
        prediction, _ = predict(torch.add, o, s, mask)
        torch.testing.assert_close(prediction[~mask], o[~mask])
        output = compose_output(f + .2, o, mask)
        torch.testing.assert_close(output[~mask], o[~mask])
        torch.testing.assert_close(output[mask], (f + .2)[mask])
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
        self.assertEqual(model.base_relation.out_channels, 64)
        self.assertEqual(len(model.base_refine), 2)
        self.assertEqual(model.middle.join.in_channels, 193)
        self.assertEqual(model.fine.join.in_channels, 353)
        fine_readout = bands.r0[..., 4:-4, 4:-4].square().mean()
        paths = (model.detail_feedback[-1].weight, model.base_relation.weight, model.middle.join.weight, bands.r1)
        gradients = torch.autograd.grad(fine_readout, paths, retain_graph=True)
        self.assertTrue(all(g.isfinite().all() and g.abs().sum() > 0 for g in gradients))
        base_state_gradient, = torch.autograd.grad(bands.r1.square().mean(), bands.base, retain_graph=True)
        self.assertGreater(base_state_gradient.abs().sum().item(), 0.)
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
        self.assertEqual(CALIBRATION.parent.name, "e2_dcr_v32_full_state_v2")
        self.assertEqual(OUTPUT.name, "e2_dcr_v32_full_state_v2")


    def test_coarse_rms_survives_signed_cancellation(self):
        p = FullDCRV32().pyramid
        x = torch.arange(32)
        detail = (2 * ((x[:, None] + x) % 2) - 1).float().expand(1, 64, -1, -1)
        zeros = torch.zeros_like(detail)
        fine = torch.cat((zeros, detail, zeros, -detail), dim=1)
        valid = torch.ones(1, 1, 32, 32, dtype=torch.bool)
        middle, m1 = p.down(fine, valid)
        coarse, _ = coarse_features(p, fine, middle, valid, m1)
        _, optical, _, sar = coarse.chunk(4, dim=1)
        torch.testing.assert_close(optical, torch.ones_like(optical))
        torch.testing.assert_close(sar, optical)
        self.assertLess(middle[..., 3:-3, 3:-3].abs().max().item(), .01)

    def test_base_joint_margin_and_analytic_contrast(self):
        mask = torch.ones(1, 1, 1, 1, dtype=torch.bool)
        one = torch.ones_like(mask, dtype=torch.float32)
        rho, beta, _ = base_relation_loss((one, one, one), (.8 * one, .8 * one, one), mask, .05)
        self.assertGreater(rho.item(), .09)
        self.assertEqual(beta.item(), 0.)
        o = torch.tensor([.2, .6, .2, .6]).view(1, 1, 2, 2)
        s = .8 - o
        candidate = variance_preserving_base(o, s, torch.ones_like(o, dtype=torch.bool))
        torch.testing.assert_close(candidate.mean(), .5 * (o.mean() + s.mean()))
        torch.testing.assert_close(candidate.std(correction=0), .5 * (o.std(correction=0) + s.std(correction=0)))

    def test_robust_calibration_budgets_and_learning_rate(self):
        rows = {name: [dict(scene_id="a", patch_sha256="same", norms=dict(L_B=1., L_D=1. / ratio, L_sat=1. / ratio)),
                       dict(scene_id="b", patch_sha256="same-b", norms=dict(L_B=1., L_D=0., L_sat=1e-14))]
                for name, ratio in zip(CATEGORIES, (1., 1., 4., 10000.))}
        weights, stats, sensitivity = summarize_calibration(rows)
        self.assertAlmostEqual(weights["lambda_D"], 2.)
        self.assertAlmostEqual(weights["lambda_R"], .5)
        self.assertGreater(sensitivity["lambda_R"]["arithmetic_over_robust"], 100.)
        self.assertTrue(all(values["L_D"]["skipped"] == 1 for values in stats.values()))
        self.assertEqual(rate_multiplier(3), 1.)
        self.assertEqual(rate_multiplier(9), 1.)
        self.assertLess(rate_multiplier(10), 1.)
        self.assertAlmostEqual(rate_multiplier(15), .2)
        self.assertEqual(rate_multiplier(19), rate_multiplier(15))

    def test_baseline_fixed_coverage_retains_model_specific_failures(self):
        ids = ["baseline-good", "baseline-bad"]
        fixed = dict(MS_SSIM=ids[:1], MS_SSIM_O=ids, MS_SSIM_S=ids)
        main = [0.] * len(METRICS)
        main[METRICS.index("MS_SSIM")] = float("nan")
        split = [0.] * len(PAIR_FIELDS)
        report = baseline_coverage(ids, fixed, {"DCR-J": [(main, split, ()), (main, split, ())]})
        self.assertEqual(report["DCR-J"]["MS_SSIM"]["newly_invalid_scene_ids"], ids[:1])
        self.assertEqual(report["DCR-J"]["MS_SSIM_O"]["newly_invalid_count"], 0)

    def test_trend_requires_both_arms_and_every_epoch_finite(self):
        ids = ["a", "b", "c"]
        def metadata(file):
            return dict(epoch=int(file.parent.name), scene_ids=ids, protocol={}, split_manifest_sha256="fixed",
                        metric_profile="fixed", output_policy="fixed", inference_precision="fp32")

        def table(file, scene_ids):
            self.assertEqual(scene_ids, ids)
            epoch, arm = int(file.parent.parent.name), file.parent.name
            if file.name == "diagnostics.csv":
                return [dict(MS_SSIM_O=.5, MS_SSIM_S=.5) for _ in ids]
            return [dict(MS_SSIM="nan" if (scene, epoch, arm) in (("a", 1, "E2-J"), ("b", 2, "DCR-J")) else .5)
                    for scene in ids]

        module = "e2_dcr_v32_full_evaluation"
        with (patch(f"{module}.read_json", side_effect=metadata), patch(f"{module}.score_table", side_effect=table),
              patch(f"{module}.sha256_file", return_value="hash"), patch(f"{module}.pending"),
              patch(f"{module}.write_csv") as write_csv, patch(f"{module}.write_json") as write_json):
            fixed_ms_trend(Path("trend"), {1: Path("1"), 2: Path("2")})
        summary = write_json.call_args.args[1]
        self.assertEqual(summary["scene_ids"]["MS_SSIM"], ["c"])
        self.assertEqual(summary["scene_ids"]["MS_SSIM_O"], ids)
        self.assertEqual([row[2] for row in write_csv.call_args.args[2]], [1, 1, 3, 3, 3, 3])


if __name__ == "__main__":
    unittest.main()
