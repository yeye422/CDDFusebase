"""Replace only the original CDDFuse Base/Detail extractor with LWPD-E2."""

from torch import nn

from lwpd import LearnableWaveletPriorDecomposition


LWPD_REPLACEMENT_VARIANT = "old_baseline_lwpd_e2"


class LWPDReplacementEncoder(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.patch_embed = original.patch_embed
        self.encoder_level1 = original.encoder_level1
        self.lwpd = LearnableWaveletPriorDecomposition(channels=64, mode="gated")

    def forward(self, optical, sar):
        optical_features = self.encoder_level1(self.patch_embed(optical))
        sar_features = self.encoder_level1(self.patch_embed(sar))
        return self.lwpd(optical_features, sar_features, sar_image=sar)
