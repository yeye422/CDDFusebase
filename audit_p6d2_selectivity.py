"""Recompute P6-D2 task evidence from prior CSVs only. No images or model calls."""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent / "test_result"
B = ROOT / "cddfuse_p6d1b_v1/baebe0488f03_e5_dev"
E = ROOT / "e2_contour_evidence_v1/holdout"


def rows(file):
    with file.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def contour():
    data = rows(E / "segments.csv")
    assert len(data) == 32 and len({r["scene"] for r in data}) == 8
    for label in ("connected", "disconnected"):
        sub = [r for r in data if r["label"] == label]
        print(
            label,
            len(sub),
            Counter((r["optical_continuous"], r["sar_continuous"]) for r in sub),
        )
        print(
            "E2 detector vs visibility",
            Counter((r["e2_continuous"], r["e2_visibility"]) for r in sub),
        )
        if label == "connected":
            for r in sub:
                if r["optical_continuous"] == "False":
                    print(
                        "weak optical",
                        r["scene"],
                        r["id"],
                        r["sar_continuous"],
                        r["e2_visibility"],
                    )
    print(
        "budget 0",
        [
            (r["method"], r["hits"])
            for r in rows(E / "operating_points.csv")
            if r["group"] == "all_connected" and int(r["budget"]) == 0
        ],
    )


def audit():
    meta = json.loads((B / "run_metadata.json").read_text(encoding="utf8"))
    ids = json.loads((B / "selected_split_manifest.json").read_text(encoding="utf8"))[
        "splits"
    ]["val"]
    assert len(set(ids)) == len(ids) == 64
    data = {}
    for arm in ("B0", "B1", "B2", "B3"):
        records = {}
        for name in ("metrics", "diagnostics"):
            rel = f"{arm}/{name}.csv"
            if (
                hashlib.sha256((B / rel).read_bytes()).hexdigest()
                != meta["artifacts"][rel]
            ):
                raise ValueError(rel)
            for row in rows(B / rel):
                i = row.pop("image")
                if i in ids:
                    records.setdefault(i, {}).update(row)
        assert set(records) == set(ids)
        data[arm] = {
            k: np.array([float(records[i][k]) for i in ids]) for k in records[ids[0]]
        }
    base = data["B0"]
    boot = np.random.default_rng(42).integers(64, size=(2000, 64))
    for arm in ("B1", "B2", "B3"):
        y = data[arm]
        print(arm, "Nabf down", sum(y["Nabf"] < base["Nabf"]))
        for dose in ("1.0", "0.5"):
            g = "grain_gain_" + dose
            assert np.all(base[g] > 1e-6)
            ratio = y[g] / base[g]
            print(dose, "grain down, point+line preserved")
            for tolerance in (0.0, 0.01, 0.03):
                good = ratio < 1
                for kind in ("point", "line"):
                    k = kind + "_proj_" + dose
                    good &= y[k] >= base[k] - tolerance
                print(tolerance, sum(good))
            for kind in ("point", "line", "private"):
                k = kind + "_proj_" + dose
                residual = y[k] - ratio * base[k]
                assert np.isfinite(residual).all()
                ci = np.quantile(residual[boot].mean(1), [0.025, 0.975])
                print(
                    kind,
                    "absolute change, excess vs scaled B0, CI, wins",
                    round((y[k] - base[k]).mean(), 5),
                    round(residual.mean(), 5),
                    ci.round(5),
                    sum(residual > 0),
                )


if __name__ == "__main__":
    contour()
    audit()
