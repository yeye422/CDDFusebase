import unittest

import torch

from e2_mcrl_v31_loss import (B_MIN, CoordinatedIntensity, MCRLV31Loss, amplitude_statistics,
                               conditional_residual, training_objective)
from train_direct_fusion import DirectFusionLosses


def basis():
    # Orthogonal, centered, unit-variance sources with exactly representable moments.
    a = torch.tensor([-1., -1., 1., 1.] * 8).reshape(1, 1, -1)
    b = torch.tensor([-1., 1., -1., 1.] * 8).reshape_as(a)
    return a, b, torch.ones_like(a, dtype=torch.bool)


def images():
    f, o, s, m = torch.rand(4, 2, 1, 64, 64, generator=torch.Generator().manual_seed(31))
    return f.requires_grad_(), o, s, m > .15


class TestConditionalAmplitude(unittest.TestCase):
    def test_partial_projection_recovers_coefficient_and_removes_copied_sar(self):
        a, b, mask = basis()
        o, s = a + .5 * b, b
        residual, use_ols = conditional_residual(o, s, mask)
        self.assertTrue(use_ols.all())
        torch.testing.assert_close(residual, a, rtol=0, atol=0)
        for f, coefficient in ((.625 * o + .875 * s, .625), (s, 0.)):
            stats = amplitude_statistics(f, o, s, mask)
            torch.testing.assert_close(stats["covariance"] / stats["variance"],
                                       torch.full_like(stats["variance"], coefficient), atol=1e-7, rtol=0)

    def test_degenerate_cases(self):
        a, b, mask = basis()
        for factor in (-1., 1.):
            residual, use_ols = conditional_residual(a, factor * a, mask)
            self.assertTrue(use_ols.all())
            self.assertFalse(residual.any())
        residual, use_ols = conditional_residual(a, 1e-3 * b, mask)
        self.assertFalse(use_ols.any())
        torch.testing.assert_close(residual, a)
        f = a.detach().clone().requires_grad_()
        stats = amplitude_statistics(f, b * 1e-8, a, mask)
        grad, = torch.autograd.grad(stats["loss"].sum(), f)
        self.assertTrue(grad.isfinite().all())

    def test_amplitude_hinge_at_and_above_cutoff(self):
        a, b, mask = basis()
        for value in (B_MIN, .5):
            f = (value * a).requires_grad_()
            stats = amplitude_statistics(f, a, b, mask)
            grad, = torch.autograd.grad(stats["loss"].sum(), f)
            self.assertEqual(float(stats["loss"].sum()), 0.)
            self.assertFalse(grad.any())

    def test_masked_amplitude_zero_and_bf16_gradient(self):
        f, o, s, mask = images()
        model = torch.nn.Conv2d(2, 1, 1)
        criterion = MCRLV31Loss()
        loss, _ = criterion.amplitude(f, o, s, mask & False)
        grad, = torch.autograd.grad(loss["L_A"], f)
        self.assertEqual(float(loss["L_A"]), 0.)
        self.assertFalse(grad.any())
        with torch.autocast("cpu", dtype=torch.bfloat16):
            f = model(torch.cat((o, s), dim=1))
            self.assertEqual(f.dtype, torch.bfloat16)
            terms, _ = criterion(f, o, s, mask)
            self.assertTrue(all(value.dtype == torch.float32 for value in terms.values()))
        (terms["L_A"] + terms["L_I_coord"] + terms["L_sat"]).backward()
        self.assertTrue(model.weight.grad.isfinite().all())


class TestCoordinatedIntensity(unittest.TestCase):
    def test_same_sign_error_retains_structural_signal_and_offset_invariance(self):
        _, o, s, mask = images()
        criterion = CoordinatedIntensity()
        target = torch.maximum(o, s)
        offset = criterion(target + .15, o, s, mask)
        self.assertLess(float(offset["L_intra"]), 1e-6)
        changed = criterion(target + .15 + .1 * o, o, s, mask)
        self.assertGreater(float(changed["L_intra"]), .005)

    def test_low_frequency_gradient_points_down_between_bounds(self):
        # Old anchor = 1, upper compatible bound = .875.
        o = torch.zeros(1, 1, 32, 32)
        s = torch.ones_like(o)
        f = torch.full_like(o, .9375, requires_grad=True)
        mask = torch.ones_like(s, dtype=torch.bool)
        values = CoordinatedIntensity()(f, o, s, mask)
        gradient, = torch.autograd.grad(.25 * values["L_B"] + .75 * values["L_T"], f)
        self.assertGreater(float(gradient.sum()), .49)
        self.assertTrue((gradient > 0).all())

    def test_invalid_sar_ignored_and_all_invalid_falls_back(self):
        f, o, s, mask = images()
        criterion = CoordinatedIntensity()
        lhs = criterion(f, o, s, mask)
        rhs = criterion(f, o, torch.where(mask, s, float("nan")), mask)
        for key in lhs:
            self.assertTrue(torch.equal(lhs[key], rhs[key]))
        empty = criterion(f, o, torch.full_like(s, float("inf")), mask & False)
        fallback = (f - o).abs().mean()
        self.assertTrue(torch.equal(empty["L_I_coord"], fallback))
        actual, = torch.autograd.grad(empty["L_I_coord"], f, retain_graph=True)
        expected, = torch.autograd.grad(fallback, f)
        self.assertTrue(torch.equal(actual, expected))

    def test_independent_intensity_and_sat_equal_v2_h(self):
        from e2_mcrl_v2_loss import MCRLV2Loss

        f, o, s, m = images()
        original, intensity, gradient = DirectFusionLosses().fusion(o, s, f, m, 10.)
        v2, _ = MCRLV2Loss()(f, o, s, m, direct_grad=False)
        terms, _ = MCRLV31Loss()(f, o, s, m, coord_grad=False)
        total = training_objective(intensity, gradient, terms, .20870825796016754, 0., False)
        expected = original + .20870825796016754 * v2["L_sat"]
        self.assertTrue(torch.equal(total, expected))
        self.assertFalse(terms["L_I_coord"].requires_grad)
        a, = torch.autograd.grad(total, f, retain_graph=True)
        b, = torch.autograd.grad(expected, f)
        self.assertTrue(torch.equal(a, b))


class TestP0(unittest.TestCase):
    def test_frozen_probe_preserves_mask_and_rms(self):
        from e2_mcrl_v31_diagnostics import BUDGET, perturb, probe_scene

        f, o, s, m = inputs_for_probe()
        criterion, original = MCRLV31Loss(), DirectFusionLosses()
        with torch.inference_mode():
            edits, stats = probe_scene(criterion, original, f, o, s, m)
        self.assertGreater(stats[4], 0.)
        for image, actual, _ in edits:
            self.assertLessEqual(actual, BUDGET + 1e-7)
            self.assertTrue(torch.equal(image[~m], f[~m]))
            self.assertTrue(((image[m] >= 0.) & (image[m] <= 1.)).all())
        out, amount, _ = perturb(f, torch.zeros_like(f), m)
        self.assertTrue(torch.equal(out, f))
        self.assertEqual(amount, 0.)

    def test_p0_candidate_gate_and_scd_only_refusal(self):
        from e2_mcrl_v31_diagnostics import probe_selection

        evidence = {"P0-Amp": {"fidelity": True, "gains": ["CC"]},
                    "P0-Rad": {"fidelity": True, "gains": ["PSNR"]},
                    "P0-AR": {"fidelity": True, "gains": ["CC", "PSNR"]}}
        self.assertEqual(probe_selection(evidence, True, ["PSNR"]), ["V3.1-A", "V3.1-AR"])
        self.assertEqual(probe_selection(evidence, True, []), ["V3.1-A"])
        self.assertEqual(probe_selection(evidence, False, ["PSNR"]), ["V3.1-R"])
        for value in evidence.values():
            value["gains"] = ["SCD"]
        self.assertEqual(probe_selection(evidence, True, []), [])

    def test_low_variance_fallback_kept_out_of_fwl_summary(self):
        from e2_mcrl_v31_diagnostics import diagnostic_summary

        row = dict(model="V2-H", scene_id="4", scale="regional", side="O", stratum="weak",
                   ols=True, residual_variance=.01, conditional_gain=.2, direct=.3, complement=.8,
                   amplitude_active=True, energy_ratio=.5)
        summary = diagnostic_summary([row, dict(row, ols=False, stratum="low_other_variance", conditional_gain=.8)])
        by_stratum = {r["stratum"]: r for r in summary}
        self.assertEqual(by_stratum["standard_ols"]["low_fraction"], 1.)
        self.assertEqual(by_stratum["low_other_variance"]["low_fraction"], 0.)


def inputs_for_probe():
    with torch.inference_mode():
        o, s, m = torch.rand(3, 1, 1, 64, 64, generator=torch.Generator().manual_seed(332))
        return s.clone(), o, s, m > .25


class TestSpecialty(unittest.TestCase):
    def test_two_weak_gains_and_fixed_ms_coverage_control_extension(self):
        import numpy as np
        import e2_mcrl_v31_evaluation as e

        ids = ["1", "2", "3"]
        h, a = e.d.H, "V3.1-A"
        base = dict(CC=.55, SCD=1.55, MS_SSIM=.58, SSIM=.53, PSNR=13.8, MI=4.6,
                    FMI=.75, VIF=.42, Qabf=.825, Nabf=.025, CC_O=.26, SSIM_O=.26, VIF_O=.12)
        candidate = dict(base, CC=.568, PSNR=14.)
        values = {key: {h: np.full(3, value), a: np.full(3, candidate[key]), e.reference.E2: np.full(3, value)}
                  for key, value in base.items()}
        rad = {h: [(0.,)] * 3, a: [(0.,)] * 3}
        screen = {"mode_a_passed": False, "mode_b_passed": True}
        special = e.assess_special(a, values, ids, screen, [], rad, 1)
        self.assertTrue(special["eligible_for_extension"])
        values["MS_SSIM"][a][0] = np.nan
        self.assertFalse(e.assess_special(a, values, ids, screen, [], rad, 1)["eligible_for_extension"])
