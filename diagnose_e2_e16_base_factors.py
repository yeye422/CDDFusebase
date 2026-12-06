"""Test low-frequency Base factors on the mature LWPD-E2 val200 output."""

import argparse
import os
from pathlib import Path

import e2_mcrl_v2_evaluation as common
import numpy as np
import torch

from diagnose_e2_dcr_v32_base_factors import B0 as DCR_B0, B1, B2, B3, B4, base_diagnostics, factor_bases
from e2_dcr_v32 import Bands, LaplacianPyramid
from e2_dcr_v32_calibration import load_parent
from run_e2_aspr_pilot import summarize, write_csv
from run_e2_dcr_v32_full import register_results
from run_e2_mcrl_pilot import pending
from run_e2_substitution_probe import BASE, MATURE_OUTPUT, METRICS, SOURCE_FIELDS, load_rows
from run_qxs_reference_test1000 import read_json, write_json
from train_direct_fusion import sha256_file

SCRIPT = Path(__file__).resolve()
RESULT = Path("test_result/e2_e16_base_factors_v1")
GROUP = "QXS-E2-E16-BASE-FACTORS-V1"
B0 = "B0_E2"
ARMS = (B0, B1, B2, B3, B4)


def cached_baseline(ids, manifest, checkpoint, protocol):
    if not MATURE_OUTPUT.exists():
        return None, ()
    meta_file = MATURE_OUTPUT / "run_metadata.json"
    meta = read_json(meta_file)
    for key in ("metric_profile", "inference_precision", "output_policy", "sar_invalid_threshold"):
        if meta[key] != protocol[key]:
            return None, ()
    if (meta["scene_ids"], meta["split_manifest_sha256"], meta["checkpoints"][common.reference.E2]) != (
            ids, sha256_file(manifest), checkpoint):
        return None, ()
    scoring_files = ("e2_drpr_evaluation.py", "run_e2_iccr_screen.py", "run_dpca_sourcewise.py", "run_dcfd_frozen.py",
                     "utils/fusion_metrics.py", "utils/reference_metrics.py", "utils/Evaluator.py")
    if not common.reference.same_scoring_sources(*[
            {name: record["evaluation_source_sha256"].get(name) for name in scoring_files} for record in (meta, protocol)]):
        return None, ()
    checks_file = MATURE_OUTPUT / "result_checksums.json"
    hashes = read_json(checks_file)
    parts, sources = [], [meta_file, checks_file]
    for file, fields in (("metrics.csv", METRICS), ("sourcewise.csv", SOURCE_FIELDS)):
        name = f"{BASE}/{file}"
        path = MATURE_OUTPUT / name
        if sha256_file(path) != hashes[name]:
            raise ValueError(f"Changed sparse-probe baseline file: {path}")
        rows = load_rows(path)
        if [row["image"] for row in rows] != ids:
            raise ValueError("Sparse-probe baseline scene order differs")
        parts.append([tuple(float(row[key]) for key in fields) for row in rows])
        sources.append(path)
    return [(quality, source, ()) for quality, source in zip(*parts)], sources


@torch.inference_mode()
def evaluate(pairs, checkpoint, device, threshold, cached=None, *, smoke=False):
    pyramid = LaplacianPyramid().to(device)
    results, diagnostic = {name: [] for name in ARMS}, []
    references = {common.reference.E2: checkpoint}
    for i, (_, scene, optical, sar, fused, o, s, valid) in enumerate(
            common.predictions(references, pairs, device, threshold)):
        bands, masks = pyramid.decompose(fused, valid)
        source, _ = pyramid.decompose(torch.cat((o, s), dim=1), valid)
        bases, targets = factor_bases(bands.base, *source.base.split(1, dim=1), masks[2])
        bases = {arm: bases[DCR_B0 if arm == B0 else arm] for arm in ARMS}
        diagnostic.extend(base_diagnostics(scene, bases, masks[2], targets))
        for name, base in bases.items():
            if name == B0:
                image = common.quantize(fused)
                if smoke:
                    _, restored = pyramid.reconstruct(Bands(base, bands.r1, bands.r0), masks)
                    np.testing.assert_array_equal(image, common.quantize(torch.where(valid, restored, fused)))
            else:
                _, restored = pyramid.reconstruct(Bands(base, bands.r1, bands.r0), masks)
                image = common.quantize(torch.where(valid, restored, fused))
            results[name].append(cached[i] if cached is not None and name == B0
                                 else common.reference.score(image, optical, sar))
    return results, diagnostic


def register_existing():
    meta = read_json(RESULT / "run_metadata.json")
    if (meta["group"] != GROUP or sha256_file(Path(meta["split_manifest"])) != meta["split_manifest_sha256"]
            or any(sha256_file(RESULT / name) != digest for name, digest in meta["artifact_sha256"].items())
            or any(sha256_file(Path(name)) != digest for name, digest in meta["reused_score_sha256"].items())):
        raise ValueError("Existing E2 Base factors archive failed its provenance check")
    register_results(RESULT, meta)


def main():
    os.chdir(SCRIPT.parent)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda", choices=("cuda",))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if RESULT.exists() and not args.smoke:
        register_existing()
        return
    device = common.v1.cuda_device(args.device)
    _, config, _, _ = common.v1.matched.inputs(device)
    _, checkpoint = load_parent()
    if checkpoint["checkpoint_sha256"] != config["parent_checkpoint_sha256"]:
        raise ValueError("Unexpected mature E2 checkpoint")
    ids, pairs, manifest = common.data("val200")
    if len(ids) != 200:
        raise ValueError("Expected the fixed val200 benchmark")
    protocol = common.protocol_for("mature_e2_base_factors", config, {common.reference.E2: checkpoint}, ids,
                                   manifest, device, training_updates=0)
    threshold = protocol["sar_invalid_threshold"]
    if args.smoke:
        results, diagnostics = evaluate(pairs[:1], checkpoint, device, threshold, smoke=True)
        print(f"Smoke {ids[0]}: exact original E2 output, {len(results)} factor variants and {len(diagnostics)} Base rows.")
        return
    cached, sources = cached_baseline(ids, manifest, checkpoint, protocol)
    results, diagnostics = evaluate(pairs, checkpoint, device, threshold, cached)
    work = pending(RESULT)
    for name in results:
        (work / name).mkdir()
    metrics = summarize(work, ids, results, [(B0, arm) for arm in ARMS[1:]], diagnostic_fields=(), source_metrics=SOURCE_FIELDS)
    write_csv(work / "base_statistics.csv", ("image", "arm", "valid_count", "target_mean", "target_std", "mean",
              "std", "spatial_corr_with_E2", "flat_E2_std_fallback", "flat_reference_spatial_fallback"), diagnostics)
    record = dict(protocol, group=GROUP, metrics=metrics, checkpoint_records=dict.fromkeys(ARMS, checkpoint),
                  treatment="optical_sar_std_matching_with_fixed_mature_e2_laplacian_details",
                  reused_score_sha256={p.as_posix(): sha256_file(p) for p in sources},
                  source_sha256={name: sha256_file(Path(name)) for name in
                                 (SCRIPT.name, "diagnose_e2_dcr_v32_base_factors.py", "e2_dcr_v32.py",
                                  "e2_dcr_v32_full_evaluation.py", "e2_mcrl_v2_evaluation.py")},
                  artifact_sha256={p.relative_to(work).as_posix(): sha256_file(p)
                                   for p in sorted(work.rglob("*")) if p.is_file()})
    write_json(work / "run_metadata.json", record)
    work.rename(RESULT)
    register_results(RESULT, record)


if __name__ == "__main__":
    main()
