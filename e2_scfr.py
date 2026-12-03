"""Source-preserving complementary feature recomposition on LWPD-E2."""

import torch
from torch import nn
from torch.nn import functional as F

from direct_fusion import DirectFusionCDDFuse
from e2_scfr_projection import conditional_features


def spatial_mixer(in_channels, hidden, out_channels):
    return nn.Sequential(nn.Conv2d(in_channels, hidden, 1), nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden),
                         nn.GELU(), nn.Conv2d(hidden, out_channels, 1))


class SCFR(nn.Module):
    ARCHITECTURE = "scfr_lwpd_e2_v1"

    def __init__(self, e2=None):
        super().__init__()
        self.e2 = DirectFusionCDDFuse("lwpd_e2") if e2 is None else e2
        if self.e2.variant != "lwpd_e2":
            raise ValueError("SCFR requires the original LWPD-E2 backbone")
        self.projection = nn.Conv2d(64, 16, 1)
        self.optical = spatial_mixer(32, 32, 32)
        self.sar = spatial_mixer(32, 32, 32)
        self.recomposition = spatial_mixer(96, 48, 96)
        # Concatenated at inference. The inherited central slice retains the decoder learning rate.
        self.side_head = nn.Parameter(torch.empty(1, 64, 3, 3))
        with torch.no_grad():
            self.recomposition[-1].weight.mul_(.03)
            self.recomposition[-1].bias.mul_(.03)
            self.side_head.normal_(std=.05 * self.context_head.weight.std().item())

    @property
    def context_head(self):
        return self.e2.decoder.output[2]

    def streams(self, optical, sar):
        bo, do, bs, ds = self.e2.encode_pair(optical, sar)
        decoder = self.e2.decoder
        vo = self.projection(decoder.reduce_channel(torch.cat((bo, do), dim=1)))
        vs = self.projection(decoder.reduce_channel(torch.cat((bs, ds), dim=1)))
        vo, vs, ro, rs = conditional_features(vo, vs)
        ho = self.optical(torch.cat((vo, ro), dim=1))
        hs = self.sar(torch.cat((vs, rs), dim=1))
        bf, df = self.e2.fuse_features(bo, do, bs, ds)
        context = decoder.encoder_level2(decoder.reduce_channel(torch.cat((bf, df), dim=1)))
        hc = decoder.output[1](decoder.output[0](context))
        return torch.cat((ho, hc, hs), dim=1)

    def kernel_parts(self):
        optical, sar = self.side_head.chunk(2, dim=1)
        return optical, self.context_head.weight, sar

    def head(self, features):
        return F.conv2d(features, torch.cat(self.kernel_parts(), dim=1), self.context_head.bias, padding=1)

    def forward(self, optical, sar, *, return_features=False):
        streams = self.streams(optical, sar)
        joined = streams + self.recomposition(streams)
        fused = self.head(joined).sigmoid()
        return (fused, joined) if return_features else fused
