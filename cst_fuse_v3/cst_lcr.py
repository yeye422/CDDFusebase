"""Local optical-query/SAR-key relation with an explicit null match."""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class LocalCrossModalRelation(nn.Module):
    def __init__(self, channels: int = 64, window_size: int = 3) -> None:
        super().__init__()
        if window_size < 1 or window_size % 2 == 0:
            raise ValueError("window_size must be an odd positive integer")
        self.channels = channels
        self.window_size = window_size
        self.query = nn.Conv2d(channels, channels, 1, bias=False)
        self.key = nn.Conv2d(channels, channels, 1, bias=False)
        self.value = nn.Conv2d(channels, channels, 1, bias=False)
        self.log_temperature = nn.Parameter(torch.zeros(()))
        self.relative_bias = nn.Parameter(torch.zeros(window_size * window_size))
        self.null_logit = nn.Parameter(torch.zeros(()))

    def forward(
        self, optical: torch.Tensor, sar: torch.Tensor, return_attention: bool = False
    ):
        if optical.shape != sar.shape:
            raise ValueError("LCR optical and SAR features must have the same shape")
        batch, channels, height, width = optical.shape
        padding = self.window_size // 2
        query = self.query(optical).unsqueeze(2)
        keys = F.unfold(
            self.key(sar), self.window_size, padding=padding
        ).reshape(batch, channels, -1, height, width)
        values = F.unfold(
            self.value(sar), self.window_size, padding=padding
        ).reshape(batch, channels, -1, height, width)
        temperature = self.log_temperature.exp().clamp_min(1e-4)
        logits = (query * keys).sum(dim=1) / (channels**0.5 * temperature)
        logits = logits + self.relative_bias.view(1, -1, 1, 1)
        null = self.null_logit.expand(batch, 1, height, width)
        attention = torch.softmax(torch.cat((logits, null), dim=1), dim=1)
        context = (attention[:, :-1].unsqueeze(1) * values).sum(dim=2)
        if return_attention:
            return context, attention
        return context
