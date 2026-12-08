import io
import unittest
from unittest.mock import Mock

import torch

from run_e2_gradient_coordination_v3 import ARM, CONTROLS, CalibratedGradients, calibrate, screen
from run_e2_gradient_coordination import STRUCTURE, coordinate
from run_e2_gradient_ownership import GUARDS


class CalibrationTests(unittest.TestCase):
    def test_conflict_preserves_post_projection_direction_and_caps_norm(self):
        o, s = torch.tensor([-2., 1.]), torch.tensor([3., 0.])
        v2_delta, _ = coordinate(o, s)
        delta, stats = calibrate(o, s)
        v2 = o + s + v2_delta
        v3 = o + s + delta
        torch.testing.assert_close(v3, v2 * (s.norm() / v2.norm()))
        torch.testing.assert_close(v3.norm(), s.norm())
        self.assertAlmostEqual(stats[-2], 1 / (5 ** 0.5))
        self.assertAlmostEqual(stats[-1], 0)

    def test_non_conflicting_and_zero_gradients_keep_the_sum(self):
        for vectors in (([1., 2.], [0., 2.]), ([0., 0.], [0., 0.])):
            optical, sar = map(torch.tensor, vectors)
            correction, stats = calibrate(optical, sar)
            torch.testing.assert_close(correction, torch.zeros_like(correction))
            self.assertEqual(stats[6], 1.0)
            self.assertEqual(stats[7], stats[3])

    def test_update_correction_preserves_unrelated_gradients(self):
        slots = CalibratedGradients.__new__(CalibratedGradients)
        shared, decoder = (torch.nn.Parameter(torch.zeros(2)) for _ in range(2))
        base = torch.tensor([0.3, -0.4])
        slots.parameters = (shared, decoder)
        slots.sizes = [1, 1]
        slots.slots = (
            (torch.tensor([-2., 1.]), torch.tensor([0., 1.])),
            (torch.tensor([3., 0.]), torch.tensor([0., 3.])),
        )
        shared.grad = base + slots.slots[0][0] + slots.slots[1][0]
        decoder.grad = base + slots.slots[0][1] + slots.slots[1][1]
        expected = base + torch.tensor([3., 1.]) * (3 / (10 ** .5))
        slots.apply()
        torch.testing.assert_close(shared.grad, expected)
        torch.testing.assert_close(decoder.grad, base + torch.tensor([0., 4.]))
        self.assertTrue(all(torch.count_nonzero(t).item() == 0 for slot in slots.slots for t in slot))

    def test_screen_requires_information_recovery_against_v2(self):
        def evaluate(fmi_interval):
            path = Mock()
            rows = ["control,candidate,metric,common_count,candidate_minus_control,ci_low,ci_high"]
            for control in CONTROLS:
                for metric in (*STRUCTURE, "PSNR", *GUARDS):
                    values = "0.002,0.001,0.003"
                    if metric == "Nabf":
                        values = "-0.001,-0.002,-0.0001"
                    elif (control, metric) == ("V2", "FMI"):
                        values = fmi_interval
                    rows.append(f"{control},{ARM},{metric},200,{values}")
            path.open.return_value = io.StringIO("\n".join(rows))
            return screen(path)

        self.assertTrue(evaluate("0.01,0.001,0.03")["passed"])
        self.assertFalse(evaluate("0.01,-0.001,0.03")["passed"])


if __name__ == "__main__":
    unittest.main()
