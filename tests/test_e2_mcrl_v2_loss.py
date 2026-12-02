import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from e2_mcrl_loss import MCRLLoss
from e2_mcrl_v2_loss import MCRLV2Loss, combined_loss, source_compatible_margin
from train_direct_fusion import DirectFusionLosses


def inputs():
    fused, optical, sar, valid = torch.rand(4, 2, 1, 64, 64, generator=torch.Generator().manual_seed(621))
    return fused.requires_grad_(), optical, sar, valid > .15


class TestMCRLV2Loss(unittest.TestCase):
    def test_zero_weights_preserve_original_value_and_gradient(self):
        f, o, s, m = inputs()
        original, _, _ = DirectFusionLosses().fusion(o, s, f, m, 10.)
        losses, _ = MCRLV2Loss()(f, o, s, m)
        unchanged = combined_loss(original, losses, 0., 0.)
        self.assertIs(unchanged, original)
        expected, = torch.autograd.grad(original, f, retain_graph=True)
        actual, = torch.autograd.grad(unchanged, f)
        self.assertTrue(torch.equal(actual, expected))

    def test_active_hinge_matches_v1_gradient(self):
        _, o, s, _ = inputs()
        m = torch.ones_like(o, dtype=torch.bool)
        f = torch.zeros_like(o, requires_grad=True)
        losses, _ = MCRLV2Loss()(f, o, s, m, v1_grad=True)
        expected = MCRLLoss()(f, o, s, m)
        torch.testing.assert_close(losses["L_rel_v1"], expected)
        first, = torch.autograd.grad(expected, f)
        actual, = torch.autograd.grad(losses["L_sat"], f)
        torch.testing.assert_close(actual, first)

    def test_satisfied_hinge_has_zero_gradient(self):
        _, o, s, _ = inputs()
        f = (o + s).requires_grad_()
        m = torch.ones_like(f, dtype=torch.bool)
        losses, _ = MCRLV2Loss()(f, o, s, m)
        grad, = torch.autograd.grad(losses["L_sat"], f)
        self.assertEqual(float(losses["L_sat"]), 0.)
        self.assertFalse(grad.any())

    def test_identical_opposite_and_degenerate_source_margins(self):
        o = torch.linspace(-1., 1., 64).unsqueeze(0).requires_grad_()
        m = torch.ones_like(o, dtype=torch.bool)
        for s, expected in ((o, .85), (-o, 0.), (torch.zeros_like(o), .85 / 2**.5)):
            with self.subTest(expected=expected):
                _, margin = source_compatible_margin(o, s, m)
                self.assertFalse(margin.requires_grad)
                self.assertAlmostEqual(float(margin), expected, places=5)

    def test_flat_sources_and_all_invalid_masks(self):
        for case in ("both_flat", "no_valid_samples", "one_flat"):
            with self.subTest(case=case):
                f, o, s, m = inputs()
                if case in ("one_flat", "both_flat"):
                    o = torch.zeros_like(o)
                if case == "both_flat":
                    s = torch.zeros_like(s)
                if case == "no_valid_samples":
                    m = m & False
                losses, rates = MCRLV2Loss()(f, o, s, m, diagnostics=True)
                loss = losses["L_sat"] + losses["L_direct"]
                grad, = torch.autograd.grad(loss, f)
                self.assertTrue(loss.isfinite() and grad.isfinite().all())
                if case == "one_flat":
                    self.assertEqual(float(rates["regional_direct_O_weighted"]), 0.)
                else:
                    self.assertEqual(float(loss), 0.)
                    self.assertFalse(grad.any())

    def test_invalid_nan_and_inf_do_not_leak(self):
        f, o, s, m = inputs()
        module = MCRLV2Loss()
        clean, _ = module(f, o, s, m)
        changed, _ = module(torch.where(m, f, float("nan")), torch.where(m, o, float("inf")),
                            torch.where(m, s, -10.), m)
        for key in clean:
            self.assertTrue(torch.equal(clean[key], changed[key]), key)
        grad, = torch.autograd.grad(changed["L_sat"] + changed["L_direct"], f)
        self.assertTrue(grad.isfinite().all())
        self.assertFalse(grad[~m].any())

    def test_bf16_forward_fp32_losses_and_isolated_diagnostic_branches(self):
        _, o, s, m = inputs()
        model = torch.nn.Conv2d(2, 1, 1)
        relation = MCRLV2Loss()
        for prediction in (o, s):
            fused = prediction.detach().requires_grad_()
            losses, _ = relation(fused, o, s, m)
            grad, = torch.autograd.grad(losses["L_sat"] + losses["L_direct"], fused)
            self.assertTrue(grad.isfinite().all())
        with torch.autocast("cpu", dtype=torch.bfloat16):
            fused = model(torch.cat((o, s), dim=1))
            self.assertEqual(fused.dtype, torch.bfloat16)
            h, _ = relation(fused, o, s, m, direct_grad=False)
            self.assertFalse(h["L_direct"].requires_grad)
            self.assertFalse(h["L_rel_v1"].requires_grad)
            self.assertTrue(h["L_sat"].requires_grad)
            losses, _ = relation(fused, o, s, m)
            self.assertTrue(all(value.dtype == torch.float32 for value in losses.values()))
        (losses["L_sat"] + losses["L_direct"]).backward()
        self.assertTrue(model.weight.grad.isfinite().all())


class TestMCRLV2Evaluation(unittest.TestCase):
    def test_screening_keeps_scd_only_as_manual_review(self):
        import e2_mcrl_v2_evaluation as e

        ids = ["a", "b"]
        data = (1.,) * len(e.reference.METRICS)
        source = (1.,) * len(e.v1.matched.PAIR_FIELDS)
        scd = e.reference.METRICS.index("SCD")
        higher_scd = list(data)
        higher_scd[scd] = 1.6
        results = {name: [(data, source, ())] * len(ids) for name in (*e.reference.CONTROLS, e.V1_R1)}
        results["V2-H"] = [(higher_scd, source, ())] * len(ids)
        results["V2-HD"] = results["V2-H"]
        with patch.object(e, "write_csv") as csvs, patch.object(e, "write_json") as jsons:
            e.analyze(Path("."), ids, results, e.v2.ARMS, e.FT_R1, e.V1_R1)
        official = jsons.call_args_list[0].args[1]["candidates"]
        specialty = jsons.call_args_list[1].args[1]["candidates"]
        self.assertTrue(official["V2-H"]["mode_b_passed"])
        self.assertEqual(official["V2-H"]["continuation_signal"], "manual_review_scd_or_information_only")
        self.assertFalse(specialty["V2-HD"]["eligible_for_val1000"])
        self.assertEqual({r[:2] for r in csvs.call_args_list[1].args[2]},
                         {(e.V1_R1, "V2-H"), ("V2-H", "V2-HD"), (e.FT_R1, "V2-HD"), (e.V1_R1, "V2-HD")})
