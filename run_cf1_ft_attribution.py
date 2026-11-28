"""Frozen CF1/CF1-FT image-path attribution and objective gradient probe."""

import argparse
import csv
import os
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
from torch.nn import functional as F

import run_rjrf_frozen as ft
from dcfd_losses import DCFDLoss
from e2_rjrf import reconstruction_terms, rms
from rjrf_evaluation import absolute_gates, evaluation_row, paired_stats
from run_dcfd_frozen import device_identity, quantize, source_pair
from run_dpca_sourcewise import SOURCE_FIELDS
from run_dpca_val200 import CLIPPING, ENERGY, METRICS, clipping, compose, confidence_interval, path_energy
from run_e2_aspr_pilot import summarize, write_csv
from run_e2_matched_no_pac import register_many
from run_e2_source_interval_val import read_metric_rows
from run_qxs_reference_test1000 import MANIFEST, read_json, write_json
from train_direct_fusion import DirectFusionLosses, sha256_file
from utils.fusion_metrics import DEFAULT_PROFILE, FusionEvaluator


OUTPUT = Path("test_result/e2_cf1_ft_attribution_v1")
ARCHIVE = Path("test_result/e2_rjrf_b_v2/val200/offset200/epoch_002")
BASELINE, CANDIDATE = "CF1-E04", "CF1-FT-E02"
ARMS = {"A": (0, 0), "B": (1, 0), "C": (0, 1), "D": (1, 1)}
CONTRASTS = (("A", "B"), ("A", "C"), ("A", "D"), ("B", "D"), ("C", "D"))
OFFSET, COUNT, PROBE_COUNT = 200, 200, 16
PROBE_SCALES = (1, 2, 4)
MOVES = ("fusion_025", "fusion_100", "optical_matched")
PARAMETERS = {"base_fusion": ft.BASE_LR, "decoder": ft.OTHER_LR, "cfdr": ft.OTHER_LR}


def inputs(device):
    parent, base, splits = ft.inputs()
    config_path = ft.ROOT / "config.json"
    config = read_json(config_path)
    if any(config.get(key) != value for key, value in base.items()):
        raise ValueError("CF1-FT configuration differs from the archived training protocol")
    digest = sha256_file(config_path)
    candidate = ft.load_saved(ft.CONTROL, 2, digest)
    if candidate["warmup_sha256"] is not None:
        raise ValueError("Expected the original CF1-FT control without alignment warmup")
    paths = {BASELINE: ft.PARENT, CANDIDATE: ft.checkpoint(ft.CONTROL, 2)}
    protocol = dict(dataset="QXS-SAROPT", split="val", offset=OFFSET, precision="fp32",
                    metric_profile=DEFAULT_PROFILE, output_policy="clamp_then_uint8", device=device_identity(device),
                    split_manifest=MANIFEST.as_posix(), split_manifest_sha256=config["split_manifest_sha256"],
                    checkpoint_paths={key: path.as_posix() for key, path in paths.items()},
                    checkpoint_hashes={key: sha256_file(path) for key, path in paths.items()},
                    cf1_ft_config_sha256=digest, invalid_threshold=config["invalid_threshold"],
                    gradient_weight=config["gradient_weight"], source_sha256={name: sha256_file(Path(name))
                        for name in (*ft.SOURCES, "dcfd_losses.py", Path(__file__).name)})
    return parent, candidate["model"], splits["val"][OFFSET:OFFSET + COUNT], protocol


def archived_endpoints(ids, protocol):
    aliases = {"A": (BASELINE, BASELINE), "D": (CANDIDATE, "CF1-FT")}
    metadata = ARCHIVE / "run_metadata.json"
    meta = read_json(metadata)
    if (meta["scene_ids"] != ids or meta["inference_precision"] != "fp32" or any(
            meta[key] != protocol[key] for key in ("split", "offset", "metric_profile", "output_policy", "split_manifest_sha256"))
            or any(meta["source_sha256"].get(name) != protocol["source_sha256"][name] for name in ft.EVALUATOR_FILES)
            or any(meta["checkpoint_hashes"][old] != protocol["checkpoint_hashes"][new] for new, old in aliases.values())):
        raise ValueError("Archived CF1/CF1-FT scores differ from the attribution protocol")
    evidence = {metadata.as_posix(): sha256_file(metadata)}
    rows = {}
    for arm, (_, old) in aliases.items():
        original, source = (ARCHIVE / old / name for name in ("metrics.csv", "diagnostics.csv"))
        with source.open(newline="", encoding="utf-8-sig") as file:
            records = list(csv.DictReader(file))
        if [row["image"] for row in records] != ids:
            raise ValueError(f"Unexpected archived source metric scene order: {source}")
        rows[arm] = [(score[0], tuple(float(row[key]) for key in SOURCE_FIELDS))
                     for score, row in zip(read_metric_rows(original, ids), records)]
        evidence.update({path.as_posix(): sha256_file(path) for path in (original, source)})
    return rows, evidence


@torch.inference_mode()
def evaluate_paths(models, pairs, archived, device, smoke):
    rows = {arm: [] for arm in ARMS}
    energy = []
    for index, pair in enumerate(pairs):
        _, sar, ycc, (o, s) = source_pair(pair, device)
        encoded = models[0].encode_pair(o, s)
        old, new = [reconstruction_terms(model, o, s, encoded)[0] for model in models]
        # Encoder/LWPD are identical, and CFDR source filtering is independent of the prediction.
        torch.testing.assert_close(old.source_base, new.source_base, rtol=0, atol=0)
        source_residual = torch.cat((o, s), dim=1) - old.source_base
        gain_delta = new.gain - old.gain
        detail_deltas = gain_delta[:, :2] * source_residual
        torch.testing.assert_close(detail_deltas.sum(1, keepdim=True), new.detail - old.detail, rtol=0, atol=1e-7)
        energy.append((*path_energy(old, new), *(float(rms(delta)) for delta in detail_deltas.unbind(1)),
                       *(float(value) for value in gain_delta.mean(dim=(0, 2, 3)))))
        for arm, (alpha, beta) in ARMS.items():
            raw = compose(old, new, alpha, beta)
            if arm in archived:
                endpoint = old if arm == "A" else new
                torch.testing.assert_close(raw, endpoint.raw, rtol=0, atol=0)
                metrics, source = archived[arm][index]
                if index == 0:
                    if smoke:
                        native = models[0 if arm == "A" else 1](o, s)
                        torch.testing.assert_close(raw, native, rtol=0, atol=0)
                    direct, split, _ = evaluation_row(endpoint, {}, ycc[:, :, 0], sar)
                    np.testing.assert_allclose(direct, metrics, rtol=0, atol=1e-10, equal_nan=True)
                    np.testing.assert_allclose(split, source, rtol=0, atol=1e-10, equal_nan=True)
            else:
                mixed = old._replace(raw=raw)
                metrics, source, _ = evaluation_row(mixed, {}, ycc[:, :, 0], sar)
            rows[arm].append((metrics, source, clipping(raw)))
        if index == 0 or (index + 1) % 25 == 0 or index + 1 == len(pairs):
            print(f"CF1-FT paths: {index + 1}/{len(pairs)} scenes", flush=True)
    return rows, energy


def export_paths(output, ids, rows, energy):
    for arm in ARMS:
        (output / arm).mkdir()
    summary = summarize(output, ids, rows, CONTRASTS, diagnostic_fields=CLIPPING, source_metrics=SOURCE_FIELDS)
    values = np.asarray([[(*row[0], *row[1]) for row in rows[arm]] for arm in ARMS], dtype=np.float64)
    common = np.isfinite(values).all(axis=0)
    metrics = (*METRICS, *SOURCE_FIELDS)
    effect_rows, effects, coverage, candidates = [], {}, {}, {}
    for col, name in enumerate(metrics):
        vector = dict(zip(ARMS, values[:, :, col]))
        valid = common[:, col]
        j = vector["D"][valid] - vector["B"][valid] - vector["C"][valid] + vector["A"][valid]
        effects[name] = {f"{a}_to_{b}": paired_stats(vector, valid, a, b) for a, b in CONTRASTS}
        effects[name]["interaction"] = dict(count=int(valid.sum()), delta=float(j.mean()) if len(j) else None,
                                            ci95=confidence_interval(j))
        for contrast, stats in effects[name].items():
            effect_rows.append((name, contrast, stats["count"], stats["delta"], *(stats["ci95"] or (None, None))))
        if name in ("MS_SSIM", "MS_SSIM_O", "MS_SSIM_S"):
            baseline = np.isfinite(vector["A"])
            coverage[name] = {}
            for arm, data in vector.items():
                finite = np.isfinite(data)
                lost = baseline & ~finite
                coverage[name][arm] = dict(count=int(finite.sum()), lost_ids=[ids[i] for i in np.flatnonzero(lost)],
                    gained_ids=[ids[i] for i in np.flatnonzero(~baseline & finite)],
                    fixed_cf1=paired_stats(vector, baseline, "A", arm) if baseline.any() and not lost.any() else None)
    for arm in ("B", "C", "D"):
        stats = {key: item[f"A_to_{arm}"] for key, item in effects.items()}
        ms = coverage["MS_SSIM"][arm]["fixed_cf1"]
        delta = {key: item["delta"] for key, item in stats.items()}
        delta["MS_SSIM"] = ms["delta"] if ms else None
        candidates[arm] = absolute_gates(delta, {key: item["relative_pct"] for key, item in stats.items()}, ms is not None)
    write_csv(output / "path_effects.csv", ("metric", "contrast", "count", "delta", "ci_low", "ci_high"), effect_rows)
    write_csv(output / "path_energy.csv", ("image", *ENERGY, "detail_o_gain_delta_rms", "detail_s_gain_delta_rms",
        "gain_o_mean_delta", "gain_s_mean_delta", "gain_null_mean_delta"), ((scene, *row) for scene, row in zip(ids, energy)))
    write_json(output / "coverage.json", coverage)
    write_json(output / "screening.json", dict(candidates=candidates, effects=effects))
    return summary


def optical_probe(loss, fused, optical):
    return sum((1 - loss.ssim_map(f, o)).mean() for f, o in (
        (F.avg_pool2d(fused, k), F.avg_pool2d(optical, k)) if k > 1 else (fused, optical) for k in PROBE_SCALES
    )) / len(PROBE_SCALES)


def gradient_stats(params, gf, go):
    records = []
    for group in ("all", *PARAMETERS):
        indices = [i for i, name in enumerate(params) if group == "all" or name.startswith(group + ".")]
        f = torch.cat([gf[i].detach().reshape(-1) for i in indices]).double()
        o = torch.cat([go[i].detach().reshape(-1) for i in indices]).double()
        dot, nf, no = float(f @ o), float(f.norm()), float(o.norm())
        records.append((group, nf, no, dot, max(-1., min(1., dot / (nf * no))) if nf * no else None))
    return records


def scene_probe(model, pair, protocol, device):
    _, _, ycc, (o, s) = source_pair(pair, device)
    valid = (s > protocol["invalid_threshold"] / 255).float()
    direct, structure = DirectFusionLosses().to(device), DCFDLoss().to(device)
    params = {name: p for name, p in model.named_parameters() if p.requires_grad}
    with torch.enable_grad():
        raw = model(o, s)
        lf, _, _ = direct.fusion(o, s, raw, valid, protocol["gradient_weight"])
        lo = optical_probe(structure, raw.clamp(0, 1), o)
        gf = torch.autograd.grad(lf, tuple(params.values()), retain_graph=True)
        go = torch.autograd.grad(lo, tuple(params.values()))
    if not all(bool(t.isfinite().all()) for t in (raw, lf, lo, *gf, *go)):
        raise FloatingPointError(f"Non-finite CF1 objective probe: {pair[0].stem}")
    records = gradient_stats(params, gf, go)
    rates = [PARAMETERS[name.split(".", 1)[0]] for name in params]
    df, do = (tuple(-rate * grad for rate, grad in zip(rates, tape)) for tape in (gf, go))
    nf, no = (float(torch.stack([t.double().square().sum() for t in values]).sum().sqrt()) for values in (df, do))
    scale = nf / no if no else None
    movements = []
    with torch.no_grad():
        before = quantize(raw)
        ss0 = FusionEvaluator._ssim_pair(ycc[:, :, 0], before)
        ms0 = FusionEvaluator._ms_ssim_pair(ycc[:, :, 0], before)
        for label, direction, factor in zip(MOVES, (df, df, do), (.25, 1., scale)):
            if factor is None:
                movements.append((label, *([None] * 7)))
                continue
            change = tuple(factor * t for t in direction)
            replacement = {name: parameter + d for (name, parameter), d in zip(params.items(), change)}
            after = torch.func.functional_call(model, replacement, (o, s))
            if not after.isfinite().all():
                raise FloatingPointError(f"Non-finite virtual step: {pair[0].stem}/{label}")
            step_norm = nf * factor if label != "optical_matched" else nf
            predicted = float(torch.stack([(d.double() * g.double()).sum() for d, g in zip(change, go)]).sum())
            score, _, _ = direct.fusion(o, s, after, valid, protocol["gradient_weight"])
            probe = optical_probe(structure, after.clamp(0, 1), o)
            q = quantize(after)
            ss = FusionEvaluator._ssim_pair(ycc[:, :, 0], q)
            ms = FusionEvaluator._ms_ssim_pair(ycc[:, :, 0], q)
            movements.append((label, step_norm, predicted, float(score - lf), float(probe - lo), ss - ss0,
                              ms - ms0 if np.isfinite(ms) and np.isfinite(ms0) else None, float(rms(after - raw))))
    return records, movements


GRAD_FIELDS = ("group", "fusion_l2", "optical_l2", "dot", "cosine")
MOVE_FIELDS = ("move", "step_l2", "optical_delta_first_order", "fusion_loss_delta", "optical_probe_delta",
               "optical_ssim_delta", "optical_ms_ssim_delta", "raw_image_delta_rms")


def stats(sequence):
    values = np.array([value for value in sequence if value is not None and np.isfinite(value)])
    return dict(count=len(values), mean=float(values.mean()) if len(values) else None,
                negative_count=int((values < 0).sum()), positive_count=int((values > 0).sum()),
                ci95=confidence_interval(values))


def export_probe(output, models, pairs, protocol, device):
    summaries = {}
    for name, model in models.items():
        folder = output / name
        folder.mkdir()
        frozen = ft.snapshot(model)
        grad, move = [], []
        for pair in pairs:
            scene = pair[0].stem
            g, m = scene_probe(model, pair, protocol, device)
            grad.extend((scene, *row) for row in g)
            move.extend((scene, *row) for row in m)
            print(f"{name} objective probe: {scene}", flush=True)
        ft.require_unchanged(frozen, model)
        write_csv(folder / "gradients.csv", ("image", *GRAD_FIELDS), grad)
        write_csv(folder / "virtual_steps.csv", ("image", *MOVE_FIELDS), move)
        grouped = {group: {key: stats(row[i] for row in grad if row[1] == group)
                           for i, key in enumerate(GRAD_FIELDS[1:], start=2)} for group in ("all", *PARAMETERS)}
        outcomes = {label: {key: stats(row[i] for row in move if row[1] == label)
                            for i, key in enumerate(MOVE_FIELDS[1:], start=2)} for label in MOVES}
        write_json(folder / "summary.json", dict(gradients=grouped, virtual_steps=outcomes))
        indicators = dict(mean_all_cosine=grouped["all"]["cosine"]["mean"],
                          mean_fusion_step_optical_probe_delta=outcomes["fusion_100"]["optical_probe_delta"]["mean"],
                          mean_fusion_step_fusion_loss_delta=outcomes["fusion_100"]["fusion_loss_delta"]["mean"])
        summaries[name] = {key: value for key, value in indicators.items() if value is not None}
    return summaries


def register(output, protocol, stage):
    summary_path = output / "registry_metrics.json"
    summaries = read_json(summary_path)
    paths = protocol["checkpoint_paths"]
    hashes = protocol["checkpoint_hashes"]
    group = f"QXS-CF1-FT-ATTRIBUTION-V1-{stage.upper()}-OFFSET200"
    entries = []
    for arm, metrics in summaries.items():
        primary = (BASELINE if arm == "A" else CANDIDATE) if stage == "paths" else arm
        entry = dict(id=f"{group}-{arm}", comparable_group=group, dataset="QXS-SAROPT", split="val", offset=OFFSET,
            sample_count=len(protocol["scene_ids"]), task="fusion" if stage == "paths" else "fusion_diagnostic",
            method=arm, status="development_validation", result_dir=(output / arm).as_posix(),
            metadata_path=(output / "run_metadata.json").as_posix(), checkpoint=paths[primary], checkpoint_sha256=hashes[primary],
            split_manifest=MANIFEST.as_posix(), split_manifest_sha256=protocol["split_manifest_sha256"],
            metric_profile=DEFAULT_PROFILE if stage == "paths" else "optical_ssim_gradient_probe_v1",
            output_policy=protocol["output_policy"], metrics=metrics,
            metric_source=dict(type="json_paths", path=summary_path.as_posix(), paths={key: [arm, key] for key in metrics}))
        if arm in ("B", "C"):
            entry.update(parent_checkpoint=paths[BASELINE], parent_checkpoint_sha256=hashes[BASELINE])
        entries.append(entry)
    register_many(entries)


def run(stage, device, smoke):
    parent, candidate, pairs, protocol = inputs(device)
    ids = [pair[0].stem for pair in pairs]
    if len(ids) != COUNT:
        raise ValueError("Expected fixed val200 at offset 200")
    archived = None
    if stage == "paths":
        archived, evidence = archived_endpoints(ids, protocol)
        protocol.update(archived_endpoints=evidence, arms={arm: list(v) for arm, v in ARMS.items()})
    else:
        pairs, ids = pairs[:PROBE_COUNT], ids[:PROBE_COUNT]
        protocol.update(optical_probe_scales=list(PROBE_SCALES), parameter_learning_rates=PARAMETERS, moves=list(MOVES))
    protocol["scene_ids"] = ids
    if smoke:
        pairs = pairs[:1]
    output = OUTPUT / ("val200/offset200/paths" if stage == "paths" else "val16/offset200/gradient")
    if not smoke and output.exists():
        if read_json(output / "run_metadata.json") != protocol:
            raise FileExistsError(f"Preserve previous CF1 attribution: {output}")
        register(output, protocol, stage)
        return
    models = {name: ft.make_model(ft.CONTROL, weights).to(device) for name, weights in ((BASELINE, parent), (CANDIDATE, candidate))}
    frozen = ft.snapshot(models[BASELINE], ft.FROZEN)
    ft.require_unchanged(frozen, models[CANDIDATE])
    if smoke:
        if stage == "paths":
            evaluate_paths(tuple(models.values()), pairs, archived, device, True)
        else:
            for name, model in models.items():
                grads, moves = scene_probe(model, pairs[0], protocol, device)
                print(f"{name} single scene {ids[0]}: {dict(zip(GRAD_FIELDS, grads[0]))}; "
                      f"{dict(zip(MOVE_FIELDS, moves[1]))}")
        return
    work = output.with_name(f".{output.name}-pending-{uuid4().hex}")
    work.mkdir(parents=True)
    if stage == "paths":
        rows, energy = evaluate_paths(tuple(models.values()), pairs, archived, device, False)
        summaries = export_paths(work, ids, rows, energy)
    else:
        summaries = export_probe(work, models, pairs, protocol, device)
    write_json(work / "registry_metrics.json", summaries)
    write_json(work / "run_metadata.json", protocol)
    work.rename(output)
    register(output, protocol, stage)
    print(f"CF1 attribution: {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("paths", "gradient"))
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    os.chdir(Path(__file__).resolve().parent)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for CF1 attribution")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    run(args.stage, torch.device(args.device), args.smoke)


if __name__ == "__main__":
    main()
