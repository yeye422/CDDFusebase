import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import audit_cddfuse_sources as s


class TestSources(unittest.TestCase):
    def setUp(self):
        gen = np.random.default_rng(11)
        self.o, self.s = gen.integers(1, 256, (2, 64, 64), dtype=np.uint8)
        self.s[:, :2] = 0

    def compute(self, y):
        raw = dict(zip(s.PAPER, s.E.metric_vector(y, self.o, self.s)))
        return s.diagnose(self.o, self.s, y, s.source_masks(self.o, self.s), raw, "cpu")

    def test_source_identity(self):
        for y, k in [(self.o, "O"), (self.s, "S")]:
            v = self.compute(y)
            self.assertAlmostEqual(v["SSIM_" + k], 1.0)
            self.assertEqual(v["near_" + k], 1.0)
            self.assertAlmostEqual(v["MI_" + k], s.E.EN(y))
            self.assertAlmostEqual(v["HF_" + k], 1.0)
            self.assertIn("sar_private_S_projection", v)

    def test_no_valid_sar(self):
        self.s[:] = 0
        v = self.compute(self.o)
        for key in (
            "near_S",
            "MAE_S",
            "HF_S",
            "flat_excess",
            "sar_private_S_alignment",
        ):
            self.assertTrue(np.isnan(v[key]))

    def test_summary(self):
        base = self.compute(self.o)
        data = {
            i: {(e, k): dict(base) for e in s.EPOCHS for k in s.METHODS}
            for i in ("1", "13000")
        }
        for e in s.EPOCHS:
            data["1"][e, "R5"].update(
                MI=base["MI"] - 1, MI_O=base["MI_O"] + 1, MI_S=base["MI_S"] - 2
            )
            data["1"][e, "average"]["HF_S"] = np.nan
        saved = {}

        def store(path, labels, vals):
            saved[path.name] = list(vals)

        with patch.object(Path, "mkdir"), patch.object(
            s, "rows", side_effect=store
        ), patch.object(s, "write"):
            s.summarize(Path("fake"), list(data), data)
        self.assertIn((7, "all", "HF_S", 1, 2), saved["counts.csv"])
        item = next(
            v for v in saved["mi_attribution.csv"] if v[:4] == (7, "all", "R0", "R5")
        )
        self.assertEqual(item[4:7], (2, 1, 1))
        self.assertEqual(len(saved["structure.csv"]), 63)


if __name__ == "__main__":
    unittest.main()
