"""Compare FP32 and FP16 autocast on one intact QXS pair and one gradient window per phase."""

import argparse
import os
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch

from e2_frozen_mechanism_inputs import cached_report, publish
from run_cddfuse_lwpd_full import ACCUMULATION, FullImageDataset, IMAGE_SIZE, training_args
from run_dcfd_frozen import device_identity
from run_e2_aspr_pilot import write_csv
from run_e2_iccr_validation import cuda_device
from run_e2_mcrl_pilot import pending
from run_qxs_reference_test1000 import DATA, MANIFEST, read_json, write_json
from train_direct_fusion import sha256_file
import train_OS
from utils.dataset_os import manifest_pairs


OUTPUT = Path("test_result/cddfuse_lwpd_replacement_train8000_fullimage_v1/amp_smoke_v1")
SOURCES = (Path(__file__).name, "run_cddfuse_lwpd_full.py", "train_OS.py", "cddfuse_lwpd_encoder.py",
           "net.py", "lwpd.py", "utils/loss.py", "utils/dataset_os.py", "utils/legacy_dssim.py")
INITIAL_SCALE = 1024.
original_cc = train_OS.cc


def fp32_cc(optical, sar):
    with torch.autocast("cuda", enabled=False):
        return original_cc(optical.float(), sar.float())


class FP32Losses(train_OS.OpticalSARLosses):
    def reconstruction(self, source, reconstructed, mask=None):
        with torch.autocast("cuda", enabled=False):
            return super().reconstruction(source.float(), reconstructed.float(), mask)

    def optical_gradient(self, optical, reconstructed):
        with torch.autocast("cuda", enabled=False):
            return super().optical_gradient(optical.float(), reconstructed.float())

    def fusion_old(self, optical, sar, generated, sar_valid, stage2_gradient_weight):
        with torch.autocast("cuda", enabled=False):
            return super().fusion_old(optical.float(), sar.float(), generated.float(), sar_valid, stage2_gradient_weight)


def measure(images, device, phase, amp):
    args = training_args()
    train_OS.seed_everything(args.seed)
    models = train_OS.build_models(device, args.variant)
    active = train_OS.active_names(models, phase)
    train_OS.set_train_mode(models, True, active)
    optimizers = train_OS.make_optimizers(models, args)
    losses = FP32Losses().to(device)
    scaler = torch.amp.GradScaler("cuda", enabled=amp, init_scale=INITIAL_SCALE)
    forward_dtypes = set()

    def capture_dtype(_module, _inputs, output):
        forward_dtypes.add(str(output.dtype))

    def forward_backward():
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            loss, _ = train_OS.forward_loss(models, losses, *images, phase, args)
        if loss.dtype != torch.float32:
            raise ValueError("The final loss must be reduced in FP32")
        scaler.scale(loss / ACCUMULATION).backward()
        return loss.detach()

    with models["encoder"].patch_embed.register_forward_hook(capture_dtype), patch.object(train_OS, "cc", fp32_cc):
        forward_backward()  # Warm up CUDA kernels on the same pair, without an update.
        forward_dtypes.clear()
        for name in active:
            optimizers[name].zero_grad(set_to_none=True)
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        start = perf_counter()
        batch_losses = [forward_backward() for _ in range(ACCUMULATION)]
        for name in active:
            scaler.unscale_(optimizers[name])
        gradients = [p.grad for name in active for p in models[name].parameters() if p.grad is not None]
        norm = torch.linalg.vector_norm(torch.stack([g.norm() for g in gradients]))
        finite_loss = bool(torch.stack(batch_losses).isfinite().all())
        finite_grad = bool(norm.isfinite())
        grad_norm = float(norm) if finite_grad else None
        initial_scale = scaler.get_scale()
        updated = finite_loss and finite_grad and grad_norm > 0
        if updated:
            for name in active:
                train_OS.clip_model_gradients(name, models[name], args)
                scaler.step(optimizers[name])
            updated = all(len(optimizers[name].state) > 0 for name in active)
        scaler.update()
        torch.cuda.synchronize(device)
        elapsed = perf_counter() - start
    if forward_dtypes != {"torch.float16" if amp else "torch.float32"}:
        raise ValueError(f"Unexpected precision at the shared encoder: {forward_dtypes}")
    return dict(phase=phase, precision="amp_fp16" if amp else "fp32", accumulation_steps=ACCUMULATION,
                shared_encoder_dtype=next(iter(forward_dtypes)), loss=float(torch.stack(batch_losses).mean()) if finite_loss else None,
                finite_loss=finite_loss, finite_gradients=finite_grad, grad_norm=grad_norm, updated=updated,
                scale_before=initial_scale, scale_after=scaler.get_scale(), elapsed_seconds=elapsed,
                pairs_per_second=ACCUMULATION / elapsed, peak_allocated_mib=torch.cuda.max_memory_allocated(device) / 2**20,
                peak_reserved_mib=torch.cuda.max_memory_reserved(device) / 2**20)


def main():
    os.chdir(Path(__file__).resolve().parent)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda", choices=("cuda",))
    args = parser.parse_args()
    device = cuda_device(args.device)
    pairs, _ = manifest_pairs(DATA, MANIFEST)
    dataset = FullImageDataset(pairs["val"][:1], patch_size=IMAGE_SIZE, training=False)
    *sample, scene = dataset[0]
    images = tuple(tensor[None].to(device) for tensor in sample)
    protocol = dict(split_manifest=MANIFEST.as_posix(), split_manifest_sha256=sha256_file(MANIFEST), scene=scene,
                    device=device_identity(device), batch_size=1, accumulation_steps=ACCUMULATION,
                    patch_size=IMAGE_SIZE, fp16_initial_scale=INITIAL_SCALE, initialization="seed42_from_scratch",
                    test_scope="one fixed validation pair repeated for one optimizer step per precision and phase")
    if not cached_report(OUTPUT, protocol):
        rows = []
        for phase in (1, 2):
            for amp in (False, True):
                torch.cuda.empty_cache()
                result = measure(images, device, phase, amp)
                rows.append(result)
                print(f"phase {phase} {result['precision']}: updated={result['updated']}, "
                      f"{result['pairs_per_second']:.2f} pairs/s, {result['peak_allocated_mib']:.0f} MiB peak", flush=True)
        work = pending(OUTPUT)
        write_json(work / "summary.json", {"passed": all(row["updated"] for row in rows), "measurements": rows})
        write_csv(work / "measurements.csv", list(rows[0]), (tuple(row.values()) for row in rows))
        publish(OUTPUT, work, protocol, SOURCES, [scene])
    print(OUTPUT, flush=True)
    if not read_json(OUTPUT / "summary.json")["passed"]:
        raise SystemExit("AMP or FP32 failed the finite-loss, gradient, or optimizer-step check")


if __name__ == "__main__":
    main()
