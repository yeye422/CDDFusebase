"""Source-paired Base selection. C1 and C3 differ only in the second evidence slot."""

import torch
from torch import nn

ARMS = ("C1", "C3")


class DGBF(nn.Module):
    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.context = nn.Conv2d(64, 16, 1, bias=False)
        self.content = nn.Conv2d(64, 8, 1, bias=False)
        self.evidence = nn.Conv2d(64, 8, 1, bias=False)
        self.local = nn.Sequential(
            nn.Conv2d(32, 16, 3, padding=1, bias=False), nn.GELU()
        )
        self.head = nn.Conv2d(16, 64, 1, bias=False)
        nn.init.zeros_(self.head.weight)

    def scores(self, bo, do, bs, ds):
        # Stop the decision branch at its inputs, never at the learned projections.
        bo, bs = bo.detach(), bs.detach()
        context = self.context(bo + bs)

        def score(b, d):
            evidence = b if self.arm == "C1" else d.detach()
            return self.head(
                self.local(
                    torch.cat((context, self.content(b), self.evidence(evidence)), 1)
                )
            )

        return torch.stack((score(bo, do), score(bs, ds)), dim=1)

    @staticmethod
    def combine(bo, bs, weights):
        return (2 * weights[:, 0]) * bo + (2 * weights[:, 1]) * bs

    def forward(self, bo, do, bs, ds):
        weights = self.scores(bo, do, bs, ds).softmax(dim=1)
        return self.combine(bo, bs, weights), weights
