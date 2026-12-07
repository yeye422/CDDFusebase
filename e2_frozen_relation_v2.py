"""Repair the frozen relation descriptors while reusing their historical matcher."""

import torch
from torch.nn import functional as F

from e2_frozen_mechanism_inputs import inputs
from e2_frozen_relation_evidence import EPSILON, descriptors, displacement_rows, relationship_maps
from lwpd import HaarDWT2D


def pre_lwpd_features(model, optical, sar):
    return tuple(model.encoder.encoder_level1(model.encoder.patch_embed(x)) for x in (optical, sar))


def masked_rms(values, valid):
    count = valid.sum() * values.shape[1]
    return float((torch.where(valid, values, 0.0).square().sum() / count.clamp_min(1)).sqrt())


@torch.inference_mode()
def scene_relationship_v2(scene, pair, model, device):
    optical, sar, valid, _, _ = inputs(pair, device)
    shared = pre_lwpd_features(model, optical, sar)
    _, optical_detail, _, sar_detail = model.lwpd(*shared, sar_image=sar)
    mask = (
        F.avg_pool2d(
            F.pad(valid.float(), (0, valid.shape[-1] % 2, 0, valid.shape[-2] % 2), mode="replicate"), 2
        )
        == 1
    )
    haar = HaarDWT2D().to(device)
    maps_by_source, energy = [], []
    for name, geometry, detail in zip(("O", "S"), shared, (optical_detail, sar_detail)):
        descriptor = descriptors(geometry, mask)
        # Keep the Rold path on the original LWPD Detail high bands.
        detail_bands, _ = haar(detail.float())
        descriptor["haar"] = F.normalize(
            F.avg_pool2d(
                torch.cat(detail_bands[1:], 1).abs() * mask, 3, stride=1, padding=1, count_include_pad=False
            ),
            dim=1,
            eps=EPSILON,
        )
        maps_by_source.append(descriptor)
        for input_name, tensor in (("pre_LWPD", geometry), ("LWPD_detail", detail)):
            bands, _ = haar(tensor.float())
            energy.append((scene, name, input_name, "input", masked_rms(tensor, valid)))
            energy.extend(
                (scene, name, input_name, band_name, masked_rms(band, mask))
                for band_name, band in zip(("LL", "LH", "HL", "HH"), bands)
            )
        energy.extend(
            (scene, name, "descriptor", key, masked_rms(descriptor[key], mask))
            for key in ("amplitude", "local", "single", "weight", "multi", "haar")
        )
    left, right = maps_by_source
    return displacement_rows(scene, left, right, mask), relationship_maps(left, right, mask), mask, energy
