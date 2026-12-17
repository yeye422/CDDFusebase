"""BSCR readout ablations for the original 64-channel CDDFuse decoder."""

import torch
from torch import nn

ARMS = ("R1", "R2", "R2mix", "R3")


def readout():
    last = nn.Conv2d(16, 1, 3, padding=1, bias=False)
    nn.init.zeros_(last.weight)
    return nn.Sequential(
        nn.Conv2d(64, 16, 3, padding=1, bias=False),
        nn.LeakyReLU(),
        last,
    )


class BSCRDecoder(nn.Module):
    """Wrap one unshared original decoder before creating the optimizer."""

    def __init__(self, decoder, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.original = decoder
        self.arm = arm
        if arm == "R1":
            self.log_scale = nn.Parameter(torch.zeros(2))
        else:
            self.heads = nn.ModuleList([readout(), readout()])

    def inputs(self, base, detail, context):
        if self.arm == "R2":
            return context, context
        if self.arm == "R2mix":
            return tuple(torch.cat((base[:, i::2], detail[:, i::2]), dim=1)
                         for i in range(2))
        return base, detail

    def forward(self, inp_img, base_feature, detail_feature):
        dec = self.original
        if self.arm == "R1":
            b, d = self.log_scale.exp().unbind()
            return dec(inp_img, b * base_feature, d * detail_feature)

        reduced = dec.reduce_channel(torch.cat((base_feature, detail_feature), dim=1))
        context = dec.encoder_level2(reduced)
        x, y = self.inputs(base_feature, detail_feature, context)
        logits = dec.output(context) + (self.heads[0](x) + self.heads[1](y))
        if inp_img is not None:
            logits = logits + inp_img
        return dec.sigmoid(logits), reduced
