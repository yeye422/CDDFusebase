import unittest

import torch

from run_e2_max_sar_norm_cap import TARGETS
from run_e2_max_sar_norm_cap_v2 import CALIBRATION_UPDATES, UpdateCalibration, WindowNormCap


class UpdateCalibrationTests(unittest.TestCase):
    def test_no_cap_during_calibration_and_buffers_reset(self):
        slots = WindowNormCap.__new__(WindowNormCap)
        slots.sizes = [1, 1]
        slots.parameters = tuple(torch.nn.Parameter(torch.zeros(2)) for _ in TARGETS)
        slots.slots = ((torch.tensor([1., 0.]), torch.tensor([0., 2.])),
                       (torch.tensor([0., 4.]), torch.tensor([0., 6.])))
        original = torch.tensor([3., 7.])
        for parameter in slots.parameters:
            parameter.grad = original.clone()
        rows = slots.observe_uncapped()
        self.assertEqual([row[4] for row in rows], [4., 3.])
        self.assertEqual([row[5] for row in rows], [None, None])
        self.assertEqual([row[-1] for row in rows], [False, False])
        for parameter in slots.parameters:
            torch.testing.assert_close(parameter.grad, original, rtol=0, atol=0)
        self.assertTrue(all(torch.count_nonzero(g) == 0 for source in slots.slots for g in source))

    def test_group_quantiles_freeze_at_declared_update(self):
        calibration = UpdateCalibration()
        for i in range(1, CALIBRATION_UPDATES + 1):
            calibration.observe([(TARGETS[0], 1., i, 0., i), (TARGETS[1], 1., i * 2, 0., i * 2)])
            if i == CALIBRATION_UPDATES - 1:
                with self.assertRaises(RuntimeError):
                    calibration.freeze()
        metadata = calibration.freeze()
        self.assertEqual(metadata["thresholds"], {TARGETS[0]: 24.25, TARGETS[1]: 48.5})
        self.assertEqual(metadata["first_constrained_update"], 33)
        with self.assertRaises(RuntimeError):
            calibration.observe([])
        with self.assertRaises(RuntimeError):
            calibration.freeze()

    def test_missing_ratios_cannot_silently_disable_a_group(self):
        calibration = UpdateCalibration()
        for i in range(CALIBRATION_UPDATES):
            calibration.observe([(TARGETS[0], 1., i + 1, 0., i + 1), (TARGETS[1], 0., 1., None, None)])
        with self.assertRaises(FloatingPointError):
            calibration.freeze()


if __name__ == "__main__":
    unittest.main()
