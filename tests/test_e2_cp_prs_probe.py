import unittest

import torch

from e2_cp_prs_probe import N, RELATIVE_RIDGE, common_support, inject, local_fit, predict


class ConditionalPredictionTests(unittest.TestCase):
    def test_loo_matches_explicit_refits(self):
        generator = torch.Generator().manual_seed(42)
        for width, method in ((1, "R3_ridge"), (4, "R4_ridge"), (1, "R2_ols"), (1, "R1_correlation")):
            with self.subTest(method=method):
                x = torch.randn(N, width, generator=generator)
                y = x @ torch.randn(width, width, generator=generator)
                y += 0.2 * torch.randn(N, width, generator=generator)
                absolute = 0.001
                reg = N * (RELATIVE_RIDGE * (x - x.mean(0)).square().mean() + absolute)
                estimates = []
                for i in range(N):
                    keep = torch.arange(N) != i
                    tx, ty = x[keep], y[keep]
                    xm, ym = tx.mean(0), ty.mean(0)
                    xx, yy = tx - xm, ty - ym
                    if method == "R1_correlation":
                        w = ((xx * yy).sum() / (xx.square().sum() * yy.square().sum()).sqrt()).reshape(1, 1)
                    elif method == "R2_ols":
                        w = torch.linalg.lstsq(xx, yy).solution
                    else:
                        w = torch.linalg.solve(xx.T @ xx + reg * torch.eye(width), xx.T @ yy)
                    estimates.append(ym + (x[i] - xm) @ w)
                refit = torch.stack(estimates)
                *_, loo, _q_train, q_loo, _leverage, _condition, _unstable = local_fit(
                    x[None, None], y[None, None], method, absolute
                )
                torch.testing.assert_close(loo[0, 0], refit[N // 2], atol=1e-5, rtol=1e-5)
                q = 1 - (y - refit).square().sum() / (y - y.mean(0)).square().sum()
                torch.testing.assert_close(q_loo[0, 0], q)

    def test_complete_support_and_chunked_predictions(self):
        optical = torch.arange(4 * 12 * 13, dtype=torch.float32).reshape(1, 4, 12, 13)
        target = 2 * optical + 1
        valid = torch.ones_like(optical[:, :1], dtype=torch.bool)
        valid[..., 0, 0] = False
        support = common_support(valid)
        self.assertEqual(support.shape, (4, 5))
        self.assertEqual(int(support.sum()), 19)
        all_outputs = predict(optical, target, "R2_ols", 0.001, chunk=5)
        lean = predict(optical, target, "R2_ols", 0.001, chunk=7, diagnostics=False)
        for output in (all_outputs.direct, all_outputs.overlap, all_outputs.loo, lean.loo):
            torch.testing.assert_close(output, target[0, :, 4:-4, 4:-4], atol=1e-3, rtol=0)

    def test_rms_attainment_and_caps(self):
        _, equal = inject(torch.ones(4), 2.0, 0.25)
        self.assertEqual(equal[1:], (0.5, 0.5, 2.0, "equal_rms"))
        _, below = inject(torch.zeros(4), 2.0, 0.25)
        self.assertEqual(below[-1], "low_energy")
        self.assertEqual(below[2], 0)
        _, capped = inject(torch.full((4,), 0.01), 2.0, 0.25)
        self.assertEqual(capped[-1], "gain_capped")
        self.assertAlmostEqual(capped[2], 0.025)


if __name__ == "__main__":
    unittest.main()
