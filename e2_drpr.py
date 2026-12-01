"""DRPR-V2.1 on the original LWPD-E2 feature and decoder paths."""

import torch
from torch import nn

from direct_fusion import DirectFusionCDDFuse


class ComplementaryFeatureGenerator(nn.Module):
    def __init__(self, channels=64, hidden=32):
        super().__init__()
        self.optical_norm = nn.LayerNorm(channels)
        self.sar_norm = nn.LayerNorm(channels)
        self.optical_proj = nn.Conv2d(channels, hidden, 1, bias=False)
        self.sar_proj = nn.Conv2d(channels, hidden, 1, bias=False)
        self.relation_proj = nn.Conv2d(4 * hidden, hidden, 1, bias=False)
        self.local_context = nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden, bias=False)
        self.output_proj = nn.Conv2d(hidden, channels, 1, bias=False)
        for module in (self.optical_proj, self.sar_proj, self.relation_proj, self.output_proj):
            nn.init.xavier_uniform_(module.weight)
        nn.init.kaiming_normal_(self.local_context.weight, nonlinearity="linear")

    def forward(self, optical, sar):
        o = self.optical_proj(self.optical_norm(optical.movedim(1, -1)).movedim(-1, 1))
        s = self.sar_proj(self.sar_norm(sar.movedim(1, -1)).movedim(-1, 1))
        relations = torch.cat((o, s, o * s, o - s), dim=1)
        local = self.local_context(self.relation_proj(relations))
        return self.output_proj(nn.functional.gelu(local))


class DRPRReconstruction(nn.Module):
    def __init__(self, channels=64):
        super().__init__()
        self.interaction = ComplementaryFeatureGenerator(channels)
        self.gamma = nn.Parameter(torch.zeros(()))
        self.source_merge = nn.ModuleDict({
            source: nn.Conv2d(channels, channels, 1, bias=False)
            for source in ("optical", "sar", "joint")
        })
        for projection in self.source_merge.values():
            nn.init.zeros_(projection.weight)

    def forward(self, decoder, optical, sar, joint, diagnostics):
        blocks = tuple(decoder.encoder_level2)
        states = [decoder.reduce_channel(torch.cat(features, dim=1))
                  for features in (optical, sar, joint)]
        for block in blocks[:2]:
            states = [block(state) for state in states]
        optical, sar, joint = states
        interaction = self.gamma * self.interaction(optical, sar)
        states = [optical, sar, joint + interaction]
        for block in blocks[2:]:
            states = [block(state) for state in states]
        optical, sar, evolved_joint = states
        vo = self.source_merge["optical"](optical)
        vs = self.source_merge["sar"](sar)
        vc = self.source_merge["joint"](evolved_joint)
        output = decoder.sigmoid(decoder.output(evolved_joint + vo + vs + vc))
        if not diagnostics:
            return output
        with torch.no_grad():
            def rms(value):
                return value.float().square().mean().sqrt()

            denominator = rms(evolved_joint) + 1e-8
            ratios = dict(r_O=rms(vo) / denominator, r_S=rms(vs) / denominator,
                          r_C=rms(vc) / denominator, r_int=rms(interaction) / (rms(joint) + 1e-8))
        return output, ratios


class DRPRV21(DirectFusionCDDFuse):
    ARCHITECTURE = "drpr_v21"

    def __init__(self):
        super().__init__("lwpd_e2")
        self.drpr = DRPRReconstruction()

    def load_parent(self, checkpoint):
        if checkpoint["variant"] != self.variant:
            raise ValueError("DRPR requires the original lwpd_e2 parent")
        # Strictly validate the inherited keys while preserving the new initialization.
        inherited = {name for name in self.state_dict() if not name.startswith("drpr.")}
        state = checkpoint["model"]
        if set(state) != inherited:
            raise ValueError(f"E2 state mismatch: missing={inherited - set(state)}, extra={set(state) - inherited}")
        new_state = {f"drpr.{name}": value for name, value in self.drpr.state_dict().items()}
        self.load_state_dict({**state, **new_state}, strict=True)

    def forward(self, optical, sar, *, diagnostics=False):
        bo, do, bs, ds = self.encode_pair(optical, sar)
        joint = self.fuse_features(bo, do, bs, ds)
        return self.drpr(self.decoder, (bo, do), (bs, ds), joint, diagnostics)
