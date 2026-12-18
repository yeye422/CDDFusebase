"""Decoder-only ablations. The reconstruction skip is the current source in phase I."""

import torch
from torch import nn

ARMS = ("SPRR1", "SPRR2", "SPRR3")
EPS = 1 / 255
GATE_OFFSET = -3.0


def render(arm, logits, source):
    # Only these pointwise operations run in FP32 under autocast.
    z = logits.float()
    if arm == "SPRR1":
        return z.sigmoid()
    if arm == "SPRR2":
        return (
            z.sigmoid()
            if source is None
            else (torch.logit(source.float(), eps=EPS) + z).sigmoid()
        )
    if arm == "SPRR3":
        # Independent gates with a fixed logit offset. No trainable bias.
        pos, neg = (z + GATE_OFFSET).sigmoid().chunk(2, dim=1)
        x = source.float() if source is not None else 0.5
        return x * (1 - neg) + (1 - x) * pos
    raise ValueError(arm)


class Decoder(nn.Module):
    def __init__(self, original, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.reduce_channel = original.reduce_channel
        self.encoder_level2 = original.encoder_level2
        self.output = original.output
        if arm == "SPRR3":
            last = self.output[-1]
            # Expand only after the complete backbone and both fusers have been initialized.
            with torch.random.fork_rng(devices=[]):
                head = nn.Conv2d(32, 2, 3, padding=1, bias=False)
            with torch.no_grad():
                head.weight[:1].copy_(last.weight)
            self.output[-1] = head.to(last.weight.device)

    def forward(self, inp_img, base_feature, detail_feature):
        reduced = self.reduce_channel(torch.cat((base_feature, detail_feature), 1))
        logits = self.output(self.encoder_level2(reduced))
        return render(self.arm, logits, inp_img), reduced
