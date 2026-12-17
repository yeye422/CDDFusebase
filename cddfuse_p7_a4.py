"""P7 A4. Keep the archived P7 implementation and its protocol hash intact."""

import torch
from torch.nn import functional as F

from cddfuse_p7 import P7, blocks, geometry


class A4(P7):
    def __init__(self):
        # Same layers, construction order and RNG consumption as the free baseline.
        super().__init__("A2")
        self.arm = "A4"

    def forward(self, optical, sar, valid, *, source="both", geometry_shift=(0, 0)):
        if source not in ("both", "optical", "sar"):
            raise ValueError(source)
        if (
            optical.shape != sar.shape
            or valid.shape != sar.shape
            or optical.ndim != 4
            or optical.size(1) != 1
            or any(n % 2 for n in optical.shape[-2:])
        ):
            raise ValueError("Expected matching Bx1xHxW tensors with even H,W")
        if source == "sar":
            optical = torch.zeros_like(optical)
        if source == "optical":
            sar, valid = torch.zeros_like(sar), torch.zeros_like(valid)
        om, ow, ov, ob = blocks(
            optical,
            torch.zeros_like(optical) if source == "sar" else torch.ones_like(optical),
        )
        sm, sw, sv, sb = blocks(sar, (valid > 0.5).float())
        base = self.brightness(torch.cat((om, ow, sm, sw), 1))
        o, vo = geometry(om, ow, "std")
        s, vs = geometry(sm, sw, "log")
        if geometry_shift != (0, 0):
            s, vs = (x.roll(geometry_shift, (-2, -1)) for x in (s, vs))
        encoded = [
            layer(torch.cat((x, x.abs(), v), 1))
            for layer, x, v in zip(self.encoders, (o, s), (vo, vs))
        ]
        ctx = self.context(
            torch.cat((*encoded, o.abs() * s.abs(), o.sign() * s.sign()), 1)
        )
        detail = self.detail(torch.cat((ctx, ov, sv, ob, sb), 1))
        return F.pixel_shuffle(self.free(torch.cat((base, detail), 1)).sigmoid(), 2)
