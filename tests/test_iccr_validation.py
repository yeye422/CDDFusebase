import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import run_e2_iccr_validation as validation
from utils.iccr_losses import relation_loss


class RelationLossTest(unittest.TestCase):
    def setUp(self):
        generator = torch.Generator().manual_seed(42)
        self.fused, self.optical, self.sar = (torch.rand(1, 1, 32, 32, generator=generator) for _ in range(3))

    def test_invalid_sar_pixels_do_not_change_loss_or_gradient(self):
        valid = torch.ones_like(self.sar)
        valid[..., :5, :] = 0
        modified = torch.where(valid.bool(), self.sar, .95)
        fused = self.fused.requires_grad_()
        original = relation_loss(fused, self.optical, self.sar, valid)[2]
        alternative = relation_loss(fused, self.optical, modified, valid)[2]
        torch.testing.assert_close(original, alternative, atol=0, rtol=0)
        gradient = torch.autograd.grad(original, fused)[0]
        torch.testing.assert_close(gradient[..., :5, :], torch.zeros_like(gradient[..., :5, :]))

    def test_missing_sar_preserves_optical_supervision(self):
        total, optical, sar = relation_loss(self.fused, self.optical, self.sar, torch.zeros_like(self.sar))
        self.assertGreater(float(optical), 0)
        self.assertEqual(float(sar), 0)
        torch.testing.assert_close(total, .5 * optical)

    def test_polarity_and_per_image_normalization(self):
        x = torch.linspace(0, 1, 32).repeat(32, 1)[None, None]
        _, same, _ = relation_loss(x, x, x, torch.ones_like(x))
        _, reversed_polarity, _ = relation_loss(1 - x, x, x, torch.ones_like(x))
        self.assertEqual(float(same), 0)
        self.assertGreater(float(reversed_polarity), 0)
        torch.testing.assert_close(
            relation_loss(self.fused, self.optical, self.sar, torch.ones_like(self.sar))[1],
            2 * relation_loss(torch.cat((self.fused, x)), torch.cat((self.optical, x)),
                              torch.cat((self.sar, x)), torch.ones(2, 1, 32, 32))[1])


class FixedCohortTest(unittest.TestCase):
    def test_source_anchor_does_not_remove_scd_and_missing_ms_is_unavailable(self):
        previous = validation.previous

        def row(**changes):
            values = dict.fromkeys(previous.FIELDS, .5) | changes
            return (tuple(values[key] for key in previous.METRICS),
                    tuple(values[key] for key in previous.PAIR_FIELDS), ())

        results = {
            validation.E2: [row(), row()],
            "R6": [row(SCD=.6, MS_SSIM=.55), row(SCD=.6, MS_SSIM=.55)],
            "E2-G20": [row(MS_SSIM=float("nan")), row(MS_SSIM=.8)],
            "R2": [row(SCD=float("nan")), row(SCD=float("nan"))],
        }
        exported = {}
        with patch.object(Path, "mkdir"), patch.object(validation, "write_csv"), patch.object(
            validation, "write_json", side_effect=lambda path, data: exported.update({path.name: data})
        ):
            validation.export(Path("unused"), ["a", "b"], results)
        summaries = exported["registry_metrics.json"]
        coverage = exported["coverage.json"]
        self.assertEqual(summaries["R6"]["SCD"], .6)
        self.assertNotIn("SCD", summaries["R2"])
        self.assertNotIn("MS_SSIM", summaries["E2-G20"])
        self.assertEqual(coverage["E2-G20"]["MS_SSIM"]["lost_ids"], ["a"])


if __name__ == "__main__":
    unittest.main()
