"""Synthetic supervision and reporting tests. No dataset scan or optimizer."""

from unittest import TestCase
from unittest.mock import patch
from pathlib import Path
import json
import numpy as np
import torch
import run_cddfuse_p6d0 as r
from cddfuse_p6d0 import analyze, ownership, offset_proxy


class Distribution(TestCase):
    @classmethod
    def setUpClass(cls):
        r.configure()
        cls.device = r.d.cuda_device("cuda")
        cls.losses = r.d.FP32Losses().to(cls.device)

    def test_mass_and_ties(self):
        x = ownership(
            np.array([1.0, 0.0, 2.0, 10.0]),
            np.array([0.0, 4.0, 2.0, 0.0]),
            np.array([1, 1, 1, 0], bool),
        )
        self.assertAlmostEqual(x["s_mass"], 5 / 7)
        for k in ("s", "o", "tie"):
            self.assertAlmostEqual(x[k], 1 / 3)

    def test_flat_and_invalid(self):
        x = np.full((256, 256), 125, np.uint8)
        v = analyze(x, x, self.losses, self.device)
        self.assertEqual(v["G_tie"], 1)
        self.assertEqual(v["I_tie"], 1)
        self.assertIsNone(v["G_core_s_mass"])
        self.assertEqual(v["target_incompatible"], 0)
        v = analyze(x, np.zeros_like(x), self.losses, self.device)
        self.assertEqual(v["valid_fraction"], 0)
        self.assertIsNone(v["G_s"])
        self.assertEqual(v["G_s_full"], 0)
        json.dumps(v, allow_nan=False)

    def test_supervision(self):
        rng = np.random.default_rng(7)
        o, s = rng.integers(0, 256, size=(2, 256, 256), dtype=np.uint8)
        s[:20] = 0
        v = analyze(o, s, self.losses, self.device)
        x, y = [
            torch.tensor(im, device=self.device)[None, None].float() / 255
            for im in (o, s)
        ]
        g = self.losses.sobel
        valid = y > 0
        self.assertAlmostEqual(
            v["G_s"], float((g(y) > g(x) + 1e-6)[valid].float().mean()), places=6
        )
        self.assertAlmostEqual(v["I_s"], float((y > x)[valid].float().mean()), places=6)
        self.assertAlmostEqual(v["G_s"] + v["G_o"] + v["G_tie"], 1)
        _, li, lg = self.losses.fusion_old(x, y, x, valid.float(), 10)
        self.assertAlmostEqual(float(li), float(((y - x).relu() * valid).mean()))
        self.assertAlmostEqual(float(lg), float(((g(y) - g(x)).relu() * valid).mean()))

    def test_offset(self):
        x = np.random.default_rng(23).random((256, 256)).astype(np.float32)
        v = offset_proxy(x, np.roll(x, (1, -2), (0, 1)), np.ones_like(x, bool))
        self.assertEqual((v["offset_dx"], v["offset_dy"]), (-2, 1))
        self.assertEqual(v["offset_tiles"], 16)

    def test_distances(self):
        self.assertEqual(r.distance([1, 1, 2], [1, 2, 1, None])["ks"], 0)
        self.assertEqual(r.distance([0, 0], [1, 1])["ks"], 1)
        self.assertIsNone(r.association([2] * 10, list(range(10)))["rho"])
        self.assertAlmostEqual(r.association(range(10), range(9, -1, -1))["rho"], -1)

    def test_report(self):
        ids = [str(i) for i in range(8)] + [str(i + 12000) for i in range(8)]
        groups = dict.fromkeys(
            ("train", "val", "test", "train1024", "dev16", "dev160", "confirm160"), ids
        )
        features = {
            i: {key: float(n) for key in set(r.INPUTS + r.LINK)}
            for n, i in enumerate(ids)
        }
        outputs = {i: dict(Nabf=float(n), ssim_gap=float(n)) for n, i in enumerate(ids)}
        hist = {"test": (("control", "R5"), outputs, outputs)}
        with patch.object(r.a, "table") as csvout, patch.object(
            Path, "write_text"
        ) as report:
            r.table(Path("."), groups, features, hist)
            self.assertEqual(csvout.call_count, 4)
            self.assertIn("test control→R5", report.call_args.args[0])
