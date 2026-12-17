"""DGBF × D3 合成数据回归检查。无需训练或数据集。"""

import csv
import unittest
from pathlib import Path
from uuid import uuid4
from unittest.mock import patch

import run_dgbf_d3 as r


class CrossTest(unittest.TestCase):
    def test_loss_binding(self):
        original = r.b.components
        with patch.object(r.old, "fit") as fit, patch.object(r.loss_d3, "components") as loss:
            fit.side_effect = lambda *args: r.b.components("B0", *range(5))
            r.train_new(*([None] * 6))
            self.assertEqual([c.args[-1] for c in fit.call_args_list], ["C1", "C3"])
            self.assertEqual(loss.call_count, 2)
            loss.assert_called_with("D3", *range(5), generator=None)
        self.assertIs(r.b.components, original)

    def test_six_groups(self):
        ids = ["10", "20"]
        records = {}
        for k, value in zip(r.ARMS, [1, 2, 3, 4, 5, 8]):
            for i in ids:
                scores = [value] * len(r.d.METRICS)
                if i == "20" and k == "C0_S0":
                    scores[r.d.METRICS.index("MS_SSIM")] = None
                extra = {}
                for scale in ("1.0", "0.5"):
                    extra["grain_gain_" + scale] = -value
                    extra["point_proj_" + scale] = value
                    extra["line_proj_" + scale] = None if i == "20" else value
                records[k, i] = dict(scores=scores, extra=extra, layout={}, trials=[],
                                     mechanism={"off_mae": 0})
        work = Path("tmp") / ("dgbf_test_" + uuid4().hex)
        work.mkdir(parents=True)
        for k in r.ARMS:
            (work / k).mkdir()
        try:
            r.summary(work, ids, records, {"strata": dict.fromkeys(ids, "LL")})

            def rows(name):
                with (work / name).open(encoding="utf-8-sig") as stream:
                    return list(csv.DictReader(stream))

            row = next(x for x in rows("interaction.csv")
                       if x["metric"] == "MS_SSIM" and x["stratum"] == "all"
                       and x["contrast"] == "C3-C1")
            self.assertEqual(int(row["n"]), 1)
            self.assertEqual(float(row["interaction"]), 2)
            counts = rows("joint_summary.csv")
            self.assertEqual(len(counts), 30)
            self.assertTrue(all(x["n"] == x["retained"] == "1" for x in counts))
        finally:
            for file in work.rglob("*"):
                if file.is_file():
                    file.unlink()
            for k in r.ARMS:
                (work / k).rmdir()
            work.rmdir()
