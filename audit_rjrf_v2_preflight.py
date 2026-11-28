"""Verify equal initialization and two-step gradient startup for RJRF-B-V2."""

import argparse
from io import BytesIO
import os
from pathlib import Path
from unittest.mock import patch

import torch

import run_rjrf_frozen as v1
import run_rjrf_v2 as v2
from audit_rjrf_preflight import check_lut
from e2_rjrf import CHANNELS, reconstruction_terms
from run_dcfd_frozen import atomic_write, device_identity, require_unchanged, snapshot, source_pair
from run_qxs_reference_test1000 import write_json
from train_direct_fusion import set_seed


def check_initialization(model, control, sample, precision, device):
    initial = control.state_dict()
    state = model.state_dict()
    if any(not torch.equal(value, state[key]) for key, value in initial.items()):
        raise AssertionError("RJRF-B-V2 failed to inherit every CF1 tensor")
    o, s = sample
    errors = {}
    with torch.inference_mode():
        bo, _, bs, _ = control.encode_pair(o, s)
        # Check both source contributions against independently masked inputs.
        base = model.base_fusion
        bo, bs = bo[..., :16, :16], bs[..., :16, :16]
        ov, sv, os, so = base.attention_features(bo, bs)
        z, z_o, z_s = base.preactivations(bo, bs)
        zero = torch.zeros_like(ov)
        for output, features in ((z_o, (ov, zero, zero, so)), (z_s, (zero, sv, os, zero))):
            independent = base.transform[1](base.transform[0](base.compress(torch.cat(features, dim=1))))
            torch.testing.assert_close(output, independent, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(z_o + z_s, z, rtol=1e-5, atol=1e-6)
        for mode in dict.fromkeys(("fp32", precision)):
            with torch.autocast(device.type, dtype=v1.DTYPES[mode], enabled=mode != "fp32"):
                reference = control(o, s)
                actual, stats = reconstruction_terms(model, o, s, model.encode_pair(o, s), diagnostics=True)
                native = model(o, s)
            torch.testing.assert_close(actual.raw, reference, rtol=0, atol=0)
            torch.testing.assert_close(native, reference, rtol=0, atol=0)
            torch.testing.assert_close(actual.fused, reference.clamp(0, 1), rtol=0, atol=0)
            if not actual.raw.isfinite().all() or stats["curve_rms"].item() != 0.:
                raise AssertionError(f"{mode}: non-finite output or nonzero initial curve")
            errors[mode] = float((actual.raw - reference).abs().max())
    return dict(inherited_tensors=len(initial), source_split_matches_masked_inputs=True, max_raw_error=errors)


def check_gradients(model, parent, sample, config, splits, device, smoke):
    precision = config["precision"]
    optimizer, scaler = v1.optimizer_for(model, precision)
    if smoke and precision == "fp16":
        # Short single-scene checks use a smaller scale than the full matched P0.
        scaler = torch.amp.GradScaler("cuda", init_scale=1024.)
    base = model.base_fusion
    frozen = snapshot(model, (*v1.FROZEN, "base_fusion.scales"))
    steps = []

    def observe(_optimizer, _args, _kwargs):
        table = base.surface.tables.grad
        last = base.condition.network[-1]
        front = tuple(base.condition.network[:-1].parameters())

        def norm(parameters):
            samples = [parameter.grad.float().norm() for parameter in parameters if parameter.grad is not None]
            return float(torch.stack(samples).norm()) if samples else 0.

        inherited = [p for name, p in base.named_parameters() if not name.startswith(("condition.", "surface."))]
        if table is None:
            raise AssertionError("Missing V2 LUT gradient")
        steps.append(dict(static=float(table[0].norm()), regional=float(table[1:].norm()),
                          condition_last=norm(last.parameters()), condition_early=norm(front), inherited_base=norm(inherited)))

    if smoke:
        o, s = (source[..., 96:160, 96:160] for source in sample)
        batches = [(o, s, (s > config["invalid_threshold"]).float())] * 2
        accumulation = 1
    else:
        accumulation = config["accumulation"]
        pairs = splits["train"][:2 * accumulation * config["batch_size"]]
        batches = v1.loader(pairs, config, v1.SEED, device)
    with optimizer.register_step_pre_hook(observe):
        stats = v1.train_updates(model, batches, device, config, optimizer, scaler, attempts=2, accumulation=accumulation)
    require_unchanged(frozen, model)
    if (len(steps) != 2 or not all(torch.isfinite(torch.tensor(list(row.values()))).all() for row in steps)
            or any(steps[0][key] <= 0 for key in ("static", "condition_last", "inherited_base"))
            or any(steps[0][key] != 0 for key in ("regional", "condition_early"))
            or any(value <= 0 for value in steps[1].values())):
        raise AssertionError(f"V2 two-step gradient startup failed: {steps}")
    buffer = BytesIO()
    torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scaler=scaler.state_dict()), buffer)
    buffer.seek(0)
    saved = torch.load(buffer, map_location="cpu", weights_only=True)
    restored = v2.make_model(parent).to(device)
    restored.load_state_dict(saved["model"], strict=True)
    restored_optimizer, restored_scaler = v1.optimizer_for(restored, precision)
    restored_optimizer.load_state_dict(saved["optimizer"])
    restored_scaler.load_state_dict(saved["scaler"])
    with torch.inference_mode():
        torch.testing.assert_close(model.eval()(*sample), restored(*sample), rtol=0, atol=0)
    return steps, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    os.chdir(Path(__file__).resolve().parent)
    device = v2.cuda_device()
    parent, protocol, splits, calibration = v2.inputs(device)
    precision = protocol["precision"]
    if not args.smoke and v2.PREFLIGHT.exists():
        v2.accepted_preflight(protocol, device)
        print(f"Reusing {v2.PREFLIGHT}: {precision}")
        return
    lut_error = check_lut(device)
    set_seed(v1.SEED)
    model = v2.make_model(parent).to(device)
    control = v1.make_model(v1.CONTROL, parent).to(device)
    pair = splits["val"][200]
    sample = source_pair(pair, device)[-1]
    with v2.run_lock():
        if not args.smoke and v2.PREFLIGHT.exists():
            v2.accepted_preflight(protocol, device)
            return
        if not args.smoke:
            with patch.object(v1, "ROOT", v2.ROOT):
                v1.calibrate(model, calibration, device)
        scales = model.base_fusion.scales.detach().cpu().reshape(6, CHANNELS)
        interface = check_initialization(model, control, sample, precision, device)
        del control
        try:
            steps, stats = check_gradients(model, parent, sample, protocol, splits, device, args.smoke)
        except (FloatingPointError, AssertionError, torch.cuda.OutOfMemoryError) as error:
            raise RuntimeError(f"V2 preflight failed in the CF1-FT precision {precision}: {error}") from error
        if not args.smoke:
            report = dict(passed=True, device=device_identity(device), precision=precision, protocol=protocol,
                          scales=scales.tolist(), lut_max_error=lut_error, interface=interface,
                          steps=steps, performance=stats, scene_id=pair[0].stem)
            atomic_write(v2.PREFLIGHT, lambda temp: write_json(temp, report))
    print(f"V2 {'smoke' if args.smoke else 'preflight'} passed ({precision}): {interface}; gradients={steps}; "
          f"peak={stats['peak_memory_mib']:.0f} MiB", flush=True)


if __name__ == "__main__":
    main()
