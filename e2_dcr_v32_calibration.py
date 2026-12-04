"""Frozen P0-B calibration shared by E2-J and DCR-J."""

import hashlib
import math
from pathlib import Path, WindowsPath
from statistics import mean, median

import torch

from direct_fusion import DirectFusionCDDFuse
from e2_dcr_v32 import ARMS, DCRLoss, DCRV32
from run_e2_baseline_diagnostics import CHECKPOINT, E2_ARCHIVE, verified_checkpoint
from run_e2_mcrl_pilot import loader, pending
from run_qxs_reference_test1000 import DATA, MANIFEST, read_json, write_json
from train_direct_fusion import sha256_file
from train_lwpd import set_seed
from utils.dataset_os import manifest_pairs

MODEL_ROOT = Path("models/e2_dcr_v32")
CALIBRATION = MODEL_ROOT / "calibration.json"
SEED = 42
CATEGORIES = ("convex", "multiscale_perturbed", *ARMS)
CALIBRATION_TERMS = ("L_B", "L_D", "L_sat")
MIN_NORM = 1e-10
TARGET_RATIO = .5
SOURCES = ("e2_dcr_v32.py", "e2_dcr_v32_calibration.py", "e2_mcrl_v2_loss.py", "e2_mcrl_loss.py",
           "direct_fusion.py", "net.py", "lwpd.py", "utils/dataset_os.py")
DATASET = dict(patch_size=256, min_valid_fraction=.9, invalid_threshold=0.)


def load_parent():
    evidence = read_json(E2_ARCHIVE / "run_metadata.json")
    record = verified_checkpoint(CHECKPOINT, evidence["checkpoint_sha256"])
    with torch.serialization.safe_globals([WindowsPath]):
        parent = torch.load(CHECKPOINT, weights_only=True, map_location="cpu")
    if parent["variant"] != "lwpd_e2" or Path(parent["args"]["split_manifest"]).resolve() != MANIFEST.resolve():
        raise ValueError("Unexpected LWPD-E2 parent or split")
    return parent, record


def model_for(arm, parent, device):
    set_seed(SEED)
    if arm == "DCR-J":
        model = DCRV32()
    elif arm == "E2-J":
        model = DirectFusionCDDFuse("lwpd_e2")
    else:
        raise ValueError(f"Unknown arm: {arm}")
    for name in ("encoder", "lwpd"):
        prefix = name + "."
        state = {key.removeprefix(prefix): value for key, value in parent["model"].items() if key.startswith(prefix)}
        getattr(model, name).load_state_dict(state, strict=True)
    return model.to(device)


def predict(model, optical, sar, valid):
    o, s = (torch.where(valid, x, 0.) for x in (optical, sar))
    if isinstance(model, DCRV32):
        return model(o, s, valid)
    return model(o, s), None


def data_protocol(parent_record):
    return dict(parent_checkpoint=parent_record["checkpoint"], parent_checkpoint_sha256=parent_record["checkpoint_sha256"],
                split_manifest=MANIFEST.as_posix(), split_manifest_sha256=sha256_file(MANIFEST),
                seed=SEED, dataset_config=DATASET, source_sha256={name: sha256_file(Path(name)) for name in SOURCES})


def summarize_calibration(rows):
    ids = [row["scene_id"] for row in rows[CATEGORIES[0]]]
    if not ids or len(ids) != len(set(ids)) or any([row["scene_id"] for row in rows[name]] != ids for name in CATEGORIES):
        raise ValueError("Calibration categories must contain the same unique scenes in the same order")
    stats = {}
    for name in CATEGORIES:
        summary = {}
        for key in CALIBRATION_TERMS[1:]:
            norms = [(row["norms"]["L_B"], row["norms"][key]) for row in rows[name]]
            if any(not math.isfinite(a) or not math.isfinite(b) for a, b in norms):
                raise FloatingPointError(f"Non-finite gradient norm: {name}/{key}")
            accepted = [a / b for a, b in norms if a > MIN_NORM and b > MIN_NORM]
            if not accepted:
                raise ValueError(f"No informative gradients to calibrate {name}/{key}")
            summary[key] = dict(median_ratio=median(accepted), accepted=len(accepted), skipped=len(ids) - len(accepted),
                                median_norm=median(b for _, b in norms))
        stats[name] = summary
    weights = {weight: TARGET_RATIO * mean(stats[name][key]["median_ratio"] for name in CATEGORIES)
               for key, weight in zip(CALIBRATION_TERMS[1:], ("lambda_D", "lambda_R"))}
    if any(not math.isfinite(w) or w <= 0. for w in weights.values()):
        raise ValueError("Invalid shared weights")
    return weights, stats


def weights_for(arm, calibration):
    if arm not in ARMS:
        raise ValueError(f"Unknown arm: {arm}")
    return {key: calibration["weights"][key] for key in ("lambda_D", "lambda_R")}


def analytic_references(optical, sar, valid, pyramid):
    average = .5 * (optical + sar)
    bands, masks = pyramid.decompose(average, valid)
    height, width = average.shape[-2:]
    y = torch.arange(height, device=average.device).view(-1, 1)
    x = torch.arange(width, device=average.device)
    bands.base = bands.base + .18
    bands.r1 = 1.8 * bands.r1 + .12 * (1 - 2 * ((y[::2] // 12 + x[::2] // 12) % 2))
    bands.r0 = 2. * bands.r0 + .17 * (1 - 2 * ((y + x) % 2))
    _, perturbed = pyramid.reconstruct(bands, masks)
    return average, perturbed


def collect_calibration(parent, pairs, device):
    models = {arm: model_for(arm, parent, device).eval() for arm in ARMS}
    criterion = DCRLoss().to(device)
    rows = {name: [] for name in CATEGORIES}
    set_seed(SEED)
    for optical, sar, valid, scene, *_ in loader(pairs, dict(dataset_config=DATASET, batch_size=1)):
        digest = hashlib.sha256(torch.stack((optical, sar, valid)).numpy().tobytes()).hexdigest()
        optical, sar, valid = optical.to(device), sar.to(device), valid.to(device).bool()
        with torch.no_grad():
            references = (*analytic_references(optical, sar, valid, criterion.pyramid),
                          *(predict(models[arm], optical, sar, valid)[0] for arm in ARMS))
        for name, output in zip(CATEGORIES, references):
            output = output.detach().requires_grad_()
            losses, diagnostics = criterion(output, optical, sar, valid, diagnostics=True)
            norms = {}
            for key in CALIBRATION_TERMS:
                gradient, = torch.autograd.grad(losses[key], output, retain_graph=key != CALIBRATION_TERMS[-1])
                norms[key] = gradient.norm().item()
            values = {key: value.detach().item() for key, value in losses.items()}
            rates = {key: value.item() for key, value in diagnostics.items() if "active" in key or key.endswith("_rate")}
            rows[name].append(dict(scene_id=scene[0], patch_sha256=digest, norms=norms, losses=values, activation=rates))
    return rows


def calibrate(parent, protocol, device, samples):
    if CALIBRATION.exists():
        raise FileExistsError(f"Preserve the existing calibration: {CALIBRATION}")
    if samples < 2:
        raise ValueError("Calibration requires at least two training scenes")
    splits, _ = manifest_pairs(DATA, MANIFEST)
    train = splits["train"]
    if samples > len(train):
        raise ValueError("Calibration sample count exceeds the training split")
    order = torch.randperm(len(train), generator=torch.Generator().manual_seed(SEED)).tolist()
    rows = collect_calibration(parent, [train[index] for index in order[:samples]], device)
    weights, stats = summarize_calibration(rows)
    activation = {name: {key: mean(row["activation"][key] for row in values)
                         for key in values[0]["activation"]} for name, values in rows.items()}
    CALIBRATION.parent.mkdir(parents=True, exist_ok=True)
    temp = pending(CALIBRATION)
    write_json(temp / CALIBRATION.name, dict(protocol=protocol, weights=weights, category_stats=stats, activation=activation,
               seed=SEED, category_order=CATEGORIES, target_ratio=TARGET_RATIO, minimum_gradient_norm=MIN_NORM,
               gradient_domain="raw_output_fp32", scenes=[row["scene_id"] for row in rows[CATEGORIES[0]]], rows=rows))
    (temp / CALIBRATION.name).rename(CALIBRATION)
    temp.rmdir()
    print(f"Shared weights: {weights}", flush=True)


def load_calibration(protocol):
    record = read_json(CALIBRATION)
    if record["protocol"] != protocol:
        raise ValueError("Calibration provenance no longer matches the implementation, parent or data split")
    shared, _ = summarize_calibration(record["rows"])
    if record["weights"] != shared:
        raise ValueError("Saved calibration weights differ from the underlying measurements")
    return record
