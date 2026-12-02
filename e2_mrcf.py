"""MRCF-V1.1 fusion on the original LWPD-E2 encoder and decoder."""

import torch
from torch import nn
from torch.nn import functional as F

from direct_fusion import DirectFusionCDDFuse, _check_pair


VARIANT = "lwpd_e2_mrcf_v11"
INIT_SEED = 42
EXPERTS = 3
DISTURBANCE = .10
PARENT_LAYERS = ("base_fusion.compress", "detail_fusion.output.0", "detail_fusion.output.2")
ROUTE_NAMES = ("base", "detail_channel", "detail_spatial")


def rms(value):
    return value.float().square().mean().sqrt()


def relation_block(in_channels):
    projection = nn.Conv2d(in_channels, 32, 1)
    context = nn.Conv2d(32, 32, 3, padding=1, groups=32)
    nn.init.xavier_uniform_(projection.weight)
    nn.init.kaiming_normal_(context.weight, nonlinearity="linear")
    nn.init.zeros_(projection.bias)
    nn.init.zeros_(context.bias)
    return nn.Sequential(projection, context, nn.GELU())


class RelationEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Conv2d(64, 16, 1, bias=False)
        nn.init.xavier_uniform_(self.projection.weight)
        self.norm = nn.LayerNorm(16, eps=1e-5, elementwise_affine=False)
        self.encode = relation_block(66)

    def project(self, source):
        return self.norm(self.projection(source).movedim(1, -1)).movedim(-1, 1)

    @staticmethod
    def energy(source):
        return torch.log1p((source.float().square().mean(dim=1, keepdim=True) + 1e-6).sqrt())

    def forward(self, optical, sar):
        o, s = self.project(optical), self.project(sar)
        return self.encode(torch.cat((o, s, o - s, o * s, self.energy(optical), self.energy(sar)), dim=1))


class SpatialDynamicConv(nn.Module):
    def __init__(self, parent):
        super().__init__()
        self.channels = parent.out_channels
        self.conv = nn.Conv2d(parent.in_channels, self.channels * EXPERTS, parent.kernel_size,
                              padding=parent.padding, bias=parent.bias is not None)

    @torch.no_grad()
    def load_parent(self, weight, bias, generator):
        bank = self.conv.weight.unflatten(0, (EXPERTS, self.channels))
        noise = torch.randn(bank.shape, generator=generator, dtype=torch.float32)
        noise -= noise.mean(dim=0)
        noise *= DISTURBANCE * rms(weight.cpu()) / (rms(noise) + 1e-6)
        bank.copy_(weight.unsqueeze(0) + noise.to(weight.device))
        if self.conv.bias is not None:
            self.conv.bias.copy_(bias.repeat(EXPERTS))

    def forward(self, features, weights, diagnostics):
        experts = self.conv(features).unflatten(1, (EXPERTS, self.channels)).float()
        weights = weights.unsqueeze(2)
        weighted = (experts * weights).sum(dim=1)
        if diagnostics is not None:
            with torch.no_grad():
                average = weights.mean(dim=(-2, -1), keepdim=True)
                uniform = experts.mean(dim=1)
                global_mix = (experts * average).sum(dim=1)
                denominator = rms(weighted) + 1e-8
                mean = average.mean(dim=0).flatten()
                spatial_std = weights.std(dim=(-2, -1), unbiased=False).mean(dim=0).flatten()
                bank = self.conv.weight.unflatten(0, (EXPERTS, self.channels))
                center = bank.mean(dim=0)
                diagnostics.update({f"weight_{k + 1}": value for k, value in enumerate(mean)})
                diagnostics.update({f"spatial_std_{k + 1}": value for k, value in enumerate(spatial_std)})
                diagnostics.update(R_dyn=rms(weighted - uniform) / denominator,
                                   R_local=rms(weighted - global_mix) / denominator,
                                   expert_relative_difference=rms(bank - center) / (rms(center) + 1e-8))
        return weighted


class MRCFV11(DirectFusionCDDFuse):
    ARCHITECTURE = "mrcf_v11"

    def __init__(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(INIT_SEED)
            super().__init__("lwpd_e2")
            self.variant = VARIANT
            self.mre = nn.ModuleDict({name: RelationEncoder() for name in ("base", "detail")})
            self.crc = nn.ModuleDict({name: relation_block(64) for name in ("base", "detail")})
            self.router = nn.ModuleDict({"base": nn.Conv2d(32, 3, 1), "detail": nn.Conv2d(32, 6, 1)})
            for head in self.router.values():
                nn.init.zeros_(head.weight)
                nn.init.zeros_(head.bias)
            for path in PARENT_LAYERS:
                owner, name = path.rsplit(".", 1)
                module = self.get_submodule(owner)
                setattr(module, name, SpatialDynamicConv(getattr(module, name)))

    def load_parent(self, checkpoint):
        if checkpoint["variant"] != "lwpd_e2":
            raise ValueError("MRCF requires an original lwpd_e2 checkpoint")
        state = dict(checkpoint["model"])
        replaced = {}
        for path in PARENT_LAYERS:
            dynamic = self.get_submodule(path)
            weight = state.pop(f"{path}.weight")
            bias = state.pop(f"{path}.bias") if dynamic.conv.bias is not None else None
            replaced[path] = (weight, bias)
        new_prefixes = ("mre.", "crc.", "router.", *(f"{path}.conv." for path in PARENT_LAYERS))
        current = self.state_dict()
        new = {name for name in current if name.startswith(new_prefixes)}
        expected = set(current) - new
        if set(state) != expected:
            raise ValueError(f"MRCF parent state mismatch: missing={expected - set(state)}, extra={set(state) - expected}")
        self.load_state_dict({**current, **state}, strict=True)
        generator = torch.Generator().manual_seed(INIT_SEED)
        for path, (weight, bias) in replaced.items():
            self.get_submodule(path).load_parent(weight, bias, generator)

    @staticmethod
    def up(source, size):
        return F.interpolate(source, size=size, mode="bilinear", align_corners=False)

    def route_weights(self, bo, do, bs, ds):
        size = bo.shape[-2:]
        coarse = tuple(max(1, length // 4) for length in size)
        rb = self.mre["base"](F.adaptive_avg_pool2d(bo, coarse), F.adaptive_avg_pool2d(bs, coarse))
        rd = self.mre["detail"](do, ds)
        cb = self.crc["base"](torch.cat((rb, F.adaptive_avg_pool2d(rd, coarse)), dim=1))
        cd = self.crc["detail"](torch.cat((rd, self.up(rb, size)), dim=1))
        base = self.up(self.router["base"](cb).float(), size)
        channel, spatial = self.router["detail"](cd).chunk(2, dim=1)
        return tuple(logits.softmax(dim=1, dtype=torch.float32) for logits in (base, channel, spatial))

    def base_slots(self, optical, sar):
        base = self.base_fusion
        _check_pair(optical, sar, "Base fusion")
        oq, ok = base.optical_qk(base.optical_norm(optical)).chunk(2, dim=1)
        sq, sk = base.sar_qk(base.sar_norm(sar)).chunk(2, dim=1)
        ov, sv = base.optical_value(optical), base.sar_value(sar)
        os, _ = base._interaction(oq, sk, sv, base.raw_temperature_os)
        so, _ = base._interaction(sq, ok, ov, base.raw_temperature_so)
        return torch.cat((ov, sv, os.reshape_as(ov), so.reshape_as(sv)), dim=1)

    def fuse_features(self, bo, do, bs, ds, *, diagnostics=None):
        routes = self.route_weights(bo, do, bs, ds)
        stats = [None] * len(routes) if diagnostics is None else [dict() for _ in routes]
        base = self.base_fusion
        fused_base = base.transform(base.compress(self.base_slots(bo, bs), routes[0], stats[0]))
        detail = self.detail_fusion
        o, s, b = detail._project_inputs(do, ds, fused_base)
        joint = torch.cat((o, s), dim=1)
        slots = torch.cat((o, s, *(branch(joint) for branch in detail.scale_branches), b), dim=1)
        channel, activation, spatial = detail.output
        y = activation(channel(slots, routes[1], stats[1]))
        fused_detail = spatial(y, routes[2], stats[2])
        if diagnostics is not None:
            diagnostics.update({f"{name}_{key}": value for name, group in zip(ROUTE_NAMES, stats)
                                for key, value in group.items()})
        return fused_base, fused_detail

    def forward(self, optical, sar, return_features=False, *, diagnostics=False):
        if not diagnostics:
            return super().forward(optical, sar, return_features=return_features)
        if return_features:
            raise ValueError("Request feature tensors and route statistics in separate calls")
        stats = {}
        features = self.fuse_features(*self.encode_pair(optical, sar), diagnostics=stats)
        return self.reconstruct(optical, *features), stats
