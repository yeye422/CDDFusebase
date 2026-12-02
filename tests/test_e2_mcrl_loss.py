import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from e2_mcrl_loss import MCRLLoss, MaskConsistentPyramid, complementary_relation_loss, joint_loss
from train_direct_fusion import DirectFusionLosses


def make_images():
    generator = torch.Generator().manual_seed(42)
    fused, optical, sar, mask = torch.rand((4, 2, 1, 64, 64), generator=generator)
    return fused.requires_grad_(), optical, sar, mask > .25


class TestMCRLLoss(unittest.TestCase):
    def test_zero_weight_matches_original_loss_and_gradient(self):
        images = make_images()
        fused, optical, sar, mask = images
        original = DirectFusionLosses().fusion(optical, sar, fused, mask, 10.)
        changed = joint_loss(*original, *MCRLLoss().components(*images), 0.)[0]
        self.assertTrue(torch.equal(changed, original[0]))
        expected, = torch.autograd.grad(original[0], fused, retain_graph=True)
        actual, = torch.autograd.grad(changed, fused)
        self.assertTrue(torch.equal(actual, expected))

    def test_fixed_mask_linearity(self):
        images = make_images()
        fused, optical, sar, mask = images
        pyramid = MaskConsistentPyramid()
        for (a, _, b, active), (difference, _, _, second_active) in zip(
                pyramid(*images), pyramid(fused - sar, optical, sar, mask)):
            self.assertTrue(torch.equal(active, second_active))
            torch.testing.assert_close(difference, a - b, atol=2e-7, rtol=0)

    def test_full_mask_matches_gaussian_pooling(self):
        fused, optical, sar, mask = make_images()
        pyramid = MaskConsistentPyramid()
        scales = pyramid(fused, optical, sar, torch.ones_like(mask))
        for (stride, size, sigma), (a, b, c, active) in zip(pyramid.scales, scales):
            coordinates = torch.arange(size) - size // 2
            kernel = torch.exp(-(coordinates[:, None].square() + coordinates.square()) / (2 * sigma**2))
            kernel = (kernel / kernel.sum())[None, None]
            self.assertTrue(active.all())
            for image, scaled in zip((fused, optical, sar), (a, b, c)):
                expected = F.avg_pool2d(F.conv2d(F.pad(image, (size // 2,) * 4, mode="replicate"), kernel), stride)
                torch.testing.assert_close(scaled, expected)

    def test_invalid_pixels_including_nan_and_inf_do_not_leak(self):
        images = make_images()
        fused, optical, sar, mask = images
        bad = (*(torch.where(mask, x, invalid) for x, invalid in zip(
            (fused, optical, sar), (float("nan"), float("inf"), -999.))), mask)
        relation = MCRLLoss()
        for actual, expected in zip(relation.pyramid(*bad), relation.pyramid(*images)):
            for a, e in zip(actual, expected):
                self.assertTrue(torch.equal(a, e))
        self.assertTrue(torch.equal(relation(*bad), relation(*images)))
        grad, = torch.autograd.grad(relation(*bad), fused)
        self.assertTrue(grad.isfinite().all() and not grad[~mask].any())

    def test_region_eligibility_at_sixteen(self):
        fused = torch.arange(32, dtype=torch.float32).reshape(2, 16).requires_grad_()
        source = fused.detach().flip(1) / 32
        mask = torch.ones_like(source, dtype=torch.bool)
        mask[0, 0] = False
        losses, eligible = complementary_relation_loss(fused, source, source, mask)
        self.assertEqual(eligible.tolist(), [False, True])
        self.assertTrue(losses[0] == 0 and losses[1] > 0)
        grad, = torch.autograd.grad(losses[0], fused)
        self.assertFalse(grad.any())

    def test_all_invalid_has_zero_loss_and_gradient(self):
        fused, optical, sar, mask = make_images()
        loss = MCRLLoss()(fused, optical, sar, mask & False)
        grad, = torch.autograd.grad(loss, fused)
        self.assertTrue(loss == 0 and not grad.any())

    def test_locked_geometry_and_per_image_reduction(self):
        images = torch.rand((3, 2, 1, 256, 256), generator=torch.Generator().manual_seed(19))
        mask = torch.ones_like(images[0], dtype=torch.bool)
        mask[1] = False
        relation = MCRLLoss()
        regional, full = relation.pyramid(*images, mask)
        self.assertEqual(regional[0].shape[-2:], (128, 128))
        self.assertEqual(full[0].shape[-2:], (64, 64))
        batched = relation.components(*images, mask)
        single = relation.components(*(image[:1] for image in images), mask[:1])
        for actual, expected in zip(batched, single):
            torch.testing.assert_close(actual, .5 * expected)

    def test_constant_sources_have_zero_loss(self):
        fused, optical, sar, mask = make_images()
        loss = MCRLLoss()(fused, torch.full_like(optical, .4), torch.full_like(sar, .7), mask)
        torch.testing.assert_close(loss, torch.zeros_like(loss), atol=1e-9, rtol=0)

    def test_degenerate_residuals_and_random_gradients_are_finite(self):
        for prediction in ("sar", "optical", "random"):
            with self.subTest(prediction=prediction):
                f, o, s, mask = make_images()
                fused = dict(sar=s, optical=o, random=f)[prediction].detach().requires_grad_()
                relation = MCRLLoss()
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    loss, regional, full = relation.components(fused, o, s, mask)
                grad, = torch.autograd.grad(loss, fused)
                self.assertTrue(torch.equal(loss, .5 * (regional + full)))
                self.assertEqual(loss.dtype, torch.float32)
                self.assertTrue(loss.isfinite() and grad.isfinite().all())


class TestMCRLScreening(unittest.TestCase):
    def test_screening_accepts_the_mcrl_metric_panel(self):
        import e2_mcrl_evaluation as evaluation

        aggregate = (1.,) * len(evaluation.reference.METRICS)
        source = (1.,) * len(evaluation.matched.PAIR_FIELDS)
        results = {arm: [(aggregate, source, ())] * 2
                   for arm in (*evaluation.reference.CONTROLS, "E2-BalRel")}
        with patch.object(evaluation, "write_csv"), patch.object(evaluation, "write_json") as write:
            evaluation.analyze(Path("."), ["a", "b"], results, {"E2-BalRel": "E2-G50"}, 1)
        _, payload = write.call_args_list[1].args
        screen = payload["candidates"]["E2-BalRel"]
        self.assertIn("SCD/MI", screen["axis_pairs"])
        self.assertEqual(list(screen["axis_pairs"]), ["/".join(axis) for axis in payload["protocol"]["axes"]])

    def test_ms_ssim_coverage_and_factorial_use_their_prescribed_cohorts(self):
        from e2_mcrl_evaluation import ARMS, reference, write_factorial

        ids = ["a", "b", "c", "d"]
        values = {reference.E2: np.array([.5, .5, np.nan, .5]),
                  "E2-FT": np.array([.5, .5, .5, .5]),
                  "E2-G50": np.array([.5, .5, .5, .5]),
                  "E2-Rel": np.array([.6, np.nan, .6, .6]),
                  "E2-BalRel": np.array([.7, .7, .7, .7])}
        coverage = reference.ms_screen_comparison(values, ids, "E2-FT", "E2-Rel")
        self.assertEqual(coverage["candidate_newly_nonfinite_ids"], ["b"])
        self.assertEqual(coverage["common_ids"], ["a", "d"])
        self.assertFalse(coverage["eligible"])
        with patch("e2_mcrl_evaluation.write_csv") as write:
            write_factorial(Path("."), ids, {"MS_SSIM": values}, ARMS)
        row, = write.call_args_list[0].args[2]
        self.assertEqual(row[2:4], (3, .75))
        np.testing.assert_allclose(row[4:8], (.1, .2, .15, .1))
        self.assertEqual(row[-1], "a c d")
