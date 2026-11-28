"""Check the RJRF surface, CF1 interface, gradient flow and common CUDA precision."""

import argparse
from io import BytesIO
import os
from pathlib import Path

import torch
from torch.nn import functional as F

from e2_rjrf import BASES, CHANNELS, GRID, GROUPS, JointResponseSurface, reconstruction_terms
from run_dcfd_frozen import atomic_write, device_identity, require_unchanged, snapshot, source_pair
from run_qxs_reference_test1000 import read_json, write_json
from run_rjrf_frozen import (ARMS, BATCH, CANDIDATE, CONTROL, DTYPES, FROZEN, PREFLIGHT_UPDATES, ROOT, SEED,
                             capture_rng, inputs, loader, make_model, optimizer_for, run_lock, train_updates)
from train_direct_fusion import set_seed


def check_lut(device):
    set_seed(SEED)
    lut = JointResponseSurface().to(device)
    with torch.no_grad():
        lut.tables.normal_()
    u, v = (torch.rand(1, CHANNELS, 3, 4, device=device) * 2 - 1 for _ in range(2))
    u[..., 0, 0], v[..., 0, 0] = -1, 1
    u[..., 0, 1], v[..., 0, 1] = 1, -1
    coeff = torch.randn(1, GROUPS, BASES, 3, 4, device=device).softmax(2) - 1 / BASES
    actual, regional = lut(u, v, coeff)
    coords = torch.stack((v[0], u[0]), dim=-1)
    ref = [F.grid_sample(table.reshape(CHANNELS, 1, GRID, GRID), coords, align_corners=True).reshape_as(u)
           for table in lut.tables]
    expected = sum((response.unflatten(1, (GROUPS, CHANNELS // GROUPS)) * weight.unsqueeze(2)).flatten(1, 2)
                   for response, weight in zip(ref[1:], coeff.unbind(2)))
    torch.testing.assert_close(regional, expected, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(actual, ref[0] + expected, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(ref[0][0, :, 0, 0], lut.tables[0, :, 0, -1], rtol=0, atol=0)
    torch.testing.assert_close(ref[0][0, :, 0, 1], lut.tables[0, :, -1, 0], rtol=0, atol=0)
    static, regional = lut(u, v, torch.zeros_like(coeff))
    torch.testing.assert_close(static, ref[0], rtol=1e-5, atol=1e-6)
    if torch.count_nonzero(regional):
        raise AssertionError("Uniform routing must have exactly zero regional correction")
    return float((actual - (ref[0] + expected)).abs().max().detach())


def check_interface(parent, pair, device):
    o, s = source_pair(pair, device)[-1]
    control = make_model(CONTROL, parent).to(device)
    model = make_model(CANDIDATE, parent).to(device)
    with torch.no_grad():
        encoded = control.encode_pair(o, s)
        reference, _ = reconstruction_terms(control, o, s, encoded)
        torch.testing.assert_close(reference.raw, control(o, s), rtol=0, atol=0)
        out, _ = reconstruction_terms(model, o, s, encoded)
        torch.testing.assert_close(out.raw, model(o, s), rtol=0, atol=0)
        for inherited, copied in ((control.base_fusion.optical_value, model.base_fusion.optical_value),
                                  (control.base_fusion.sar_value, model.base_fusion.sar_value)):
            torch.testing.assert_close(inherited.weight, copied.weight, rtol=0, atol=0)
        if out.raw.shape != o.shape or out.raw.dtype != torch.float32 or out.raw.device != o.device:
            raise AssertionError("RJRF-B changed output shape, device or FP32 image dtype")
        if not out.raw.isfinite().all():
            raise FloatingPointError("RJRF-B FP32 forward is non-finite")
    bo, do, bs, ds = (x[..., :16, :16] for x in encoded)
    base = bo + model.base_fusion(bo, bs, do, ds)
    detail = model.detail_fusion(do, ds, base)
    norm = torch.autograd.grad(detail.square().mean(), base)[0].norm()
    if not norm.isfinite() or not norm > 0:
        raise AssertionError("Frozen Detail Fusion detached the Base input")
    return dict(cf1_exact=True, rjrf_cf1_head_exact=True, detail_input_gradient=float(norm))


def check_roundtrip(arm, parent, model, optimizer, scaler, sample, device, precision):
    buffer = BytesIO()
    torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                    rng=capture_rng(device)), buffer)
    buffer.seek(0)
    saved = torch.load(buffer, map_location="cpu", weights_only=True)
    restored = make_model(arm, parent).to(device)
    restored.load_state_dict(saved["model"], strict=True)
    restored_optimizer, restored_scaler = optimizer_for(restored, precision)
    restored_optimizer.load_state_dict(saved["optimizer"])
    restored_scaler.load_state_dict(saved["scaler"])
    with torch.inference_mode():
        torch.testing.assert_close(model.eval()(*sample), restored(*sample), rtol=0, atol=0)


def qualify(parent, config, splits, device, precision, *, smoke, sample):
    config = dict(config, precision=precision)
    details = {}
    for arm in ARMS:
        set_seed(SEED)
        model = make_model(arm, parent).to(device)
        frozen = snapshot(model, FROZEN)
        initial = snapshot(model, ("base_fusion.", "decoder.", "cfdr."))
        optimizer, scaler = optimizer_for(model, precision)
        if smoke:
            # A single scene and optimizer step check the production update path.
            o, s = sample
            batches = [(o, s, (s > 0).float())]
            steps, accumulation = 1, 1
        else:
            steps, accumulation = PREFLIGHT_UPDATES, config["accumulation"]
            batches = loader(splits["train"][:steps * accumulation * BATCH], config, SEED, device)
        stats = train_updates(model, batches, device, config, optimizer, scaler,
                              attempts=steps, accumulation=accumulation)
        require_unchanged(frozen, model)
        for prefix in ("base_fusion.", "decoder.", "cfdr."):
            current = snapshot(model, (prefix,))
            if not any(not torch.equal(value, initial[name]) for name, value in current.items()):
                raise AssertionError(f"{arm}: the trainable submodule {prefix} did not update")
        if arm == CANDIDATE and (stats["curve_grad_norm"] <= 0 or stats["condition_grad_norm"] <= 0):
            raise AssertionError("RJRF table and condition output must receive gradients")
        check_roundtrip(arm, parent, model, optimizer, scaler, sample, device, precision)
        stats["samples"] = int(sample[0].shape[0]) if smoke else stats["samples"]
        stats["checkpoint_roundtrip"] = True
        details[arm] = stats
        del model, optimizer, scaler
    return details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    os.chdir(Path(__file__).resolve().parent)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for RJRF-B preflight")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)
    parent, config, splits = inputs()
    properties = device_identity(device)
    if not args.smoke and (path := ROOT / "preflight.json").exists():
        old = read_json(path)
        if old["protocol"] != config or old["device"] != properties or old["selected_precision"] not in DTYPES:
            raise ValueError(f"Existing preflight has different configuration: {path}")
        print(f"Reusing {path}: {old['selected_precision']}")
        return
    set_seed(SEED)
    pair = splits["val"][200]
    lut_error = check_lut(device)
    interface = check_interface(parent, pair, device)
    sample = source_pair(pair, device)[-1]
    attempts, selected = {}, None
    for precision in DTYPES:
        if precision == "bf16" and not torch.cuda.is_bf16_supported():
            continue
        try:
            quality = qualify(parent, config, splits, device, precision, smoke=args.smoke, sample=sample)
            attempts[precision] = dict(passed=True, arms=quality)
            selected = precision
            break
        except (torch.cuda.OutOfMemoryError, FloatingPointError) as error:
            attempts[precision] = dict(passed=False, reason=str(error))
            print(f"{precision}: {error}", flush=True)
        torch.cuda.empty_cache()
    if args.smoke:
        if selected is None:
            raise RuntimeError("No shared smoke precision passed")
        print(f"RJRF-B smoke passed in {selected}; LUT max error={lut_error:.3g}; {attempts[selected]['arms']}")
        return
    with run_lock():
        path = ROOT / ("preflight.json" if selected else "preflight_failed.json")
        report = dict(protocol=config, device=properties, selected_precision=selected, precision=attempts,
                      lut_max_absolute_error=lut_error, interface=interface, scene_id=pair[0].stem,
                      expected_updates_per_arm=PREFLIGHT_UPDATES)
        atomic_write(path, lambda temp: write_json(temp, report), replace=not selected)
    if selected is None:
        raise RuntimeError(f"No shared preflight precision passed: {path}")
    print(f"RJRF-B preflight passed in {selected}: {path}")


if __name__ == "__main__":
    main()
