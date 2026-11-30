"""PrismFormer: compact convolutional pyramid with global token mixing.

This is an original detector implementation. It never loads pretrained weights.
Input: RGB float tensor [B, 3, H, W], values in [0, 1].
Output: raw predictions [B, N, 5 + num_classes] at three scales.
Prediction channels are (cx, cy, w, h, objectness, class logits); coordinates
are normalized to the input image after sigmoid decoding in decode_predictions.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn
import torch.nn.functional as F


@dataclass(frozen=True)
class PrismFormerConfig:
    num_classes: int
    width: float = 0.5
    depth: float = 0.5
    attention_heads: int = 4
    dropout: float = 0.0

    def __post_init__(self) -> None:
        if self.num_classes < 1:
            raise ValueError("num_classes must be positive")
        if self.width <= 0 or self.depth <= 0:
            raise ValueError("width and depth multipliers must be positive")
        if self.attention_heads < 1:
            raise ValueError("attention_heads must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")


def _channels(value: int, width: float) -> int:
    return max(16, int(math.ceil(value * width / 8) * 8))


class ConvNormAct(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel: int = 3, stride: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel, stride, kernel // 2, bias=False)
        self.norm = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: Tensor) -> Tensor:
        return self.act(self.norm(self.conv(x)))


class ResidualBottleneck(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        hidden = max(8, channels // 2)
        self.body = nn.Sequential(
            ConvNormAct(channels, hidden, 1),
            ConvNormAct(hidden, channels, 3),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + self.body(x)


class CSPStage(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, repeats: int):
        super().__init__()
        hidden = max(8, out_ch // 2)
        self.down = ConvNormAct(in_ch, out_ch, 3, 2)
        self.left = ConvNormAct(out_ch, hidden, 1)
        self.right = ConvNormAct(out_ch, hidden, 1)
        self.blocks = nn.Sequential(*(ResidualBottleneck(hidden) for _ in range(repeats)))
        self.merge = ConvNormAct(hidden * 2, out_ch, 1)

    def forward(self, x: Tensor) -> Tensor:
        x = self.down(x)
        return self.merge(torch.cat((self.blocks(self.left(x)), self.right(x)), dim=1))


class GlobalTokenMixer(nn.Module):
    """Spatial transformer applied to the deepest feature map only."""
    def __init__(self, channels: int, heads: int, dropout: float):
        super().__init__()
        if channels % heads:
            raise ValueError("deep feature channels must be divisible by attention_heads")
        self.heads = heads
        self.head_dim = channels // heads
        self.norm1 = nn.LayerNorm(channels)
        self.position = nn.Linear(2, channels, bias=False)
        self.qkv = nn.Linear(channels, channels * 3)
        self.attn_dropout = nn.Dropout(dropout)
        self.proj = nn.Linear(channels, channels)
        self.norm2 = nn.LayerNorm(channels)
        self.mlp = nn.Sequential(
            nn.Linear(channels, channels * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(channels * 4, channels),
        )

    def forward(self, x: Tensor) -> Tensor:
        batch, channels, height, width = x.shape
        tokens = x.flatten(2).transpose(1, 2)
        yy, xx = torch.meshgrid(
            torch.linspace(0.0, 1.0, height, device=x.device, dtype=x.dtype),
            torch.linspace(0.0, 1.0, width, device=x.device, dtype=x.dtype),
            indexing="ij",
        )
        coordinates = torch.stack((xx.reshape(-1), yy.reshape(-1)), dim=-1)
        tokens = tokens + self.position(coordinates).unsqueeze(0)
        normalized = self.norm1(tokens)
        qkv = self.qkv(normalized).reshape(batch, height * width, 3, self.heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        attention = torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        attention = self.attn_dropout(attention.softmax(dim=-1))
        mixed = torch.matmul(attention, v).transpose(1, 2).reshape(batch, height * width, channels)
        tokens = tokens + self.proj(mixed)
        tokens = tokens + self.mlp(self.norm2(tokens))
        return tokens.transpose(1, 2).reshape(batch, channels, height, width)


class DetectionHead(nn.Module):
    def __init__(self, channels: int, outputs: int):
        super().__init__()
        hidden = max(16, channels // 2)
        self.features = nn.Sequential(
            ConvNormAct(channels, hidden, 3),
            ConvNormAct(hidden, hidden, 3),
        )
        self.prediction = nn.Conv2d(hidden, outputs, 1)
        # Conservative initial objectness prior reduces early all-positive predictions.
        nn.init.constant_(self.prediction.bias[4], -4.0)

    def forward(self, x: Tensor) -> Tensor:
        raw = self.prediction(self.features(x))
        return raw.flatten(2).transpose(1, 2)


class PrismFormer(nn.Module):
    """Three-scale detector with CSP feature extraction and transformer context."""
    def __init__(self, config: PrismFormerConfig):
        super().__init__()
        self.config = config
        c1, c2, c3, c4, c5 = (_channels(v, config.width) for v in (32, 64, 128, 256, 512))
        if c5 % config.attention_heads:
            raise ValueError("deep feature channels must be divisible by attention_heads; adjust width or heads")
        repeats = max(1, round(2 * config.depth))
        self.stem = ConvNormAct(3, c1, 3, 2)
        self.stage2 = CSPStage(c1, c2, repeats)
        self.stage3 = CSPStage(c2, c3, repeats + 1)
        self.stage4 = CSPStage(c3, c4, repeats + 1)
        self.stage5 = CSPStage(c4, c5, repeats)
        self.context = GlobalTokenMixer(c5, config.attention_heads, config.dropout)

        self.lat5 = ConvNormAct(c5, c4, 1)
        self.lat4 = ConvNormAct(c4, c4, 1)
        self.lat3 = ConvNormAct(c3, c3, 1)
        self.fuse4 = ConvNormAct(c4 * 2, c4, 3)
        self.fuse3 = ConvNormAct(c4 + c3, c3, 3)
        self.pan4 = ConvNormAct(c3 + c4, c4, 3)
        self.pan5 = ConvNormAct(c4 + c5, c5, 3)

        output_channels = 5 + config.num_classes
        self.head_s8 = DetectionHead(c3, output_channels)
        self.head_s16 = DetectionHead(c4, output_channels)
        self.head_s32 = DetectionHead(c5, output_channels)
        self._initialize_weights()

    def _initialize_weights(self) -> None:
        # Every parameter starts from this model's own initialization; no external weights.
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, (nn.BatchNorm2d, nn.LayerNorm)):
                if module.weight is not None:
                    nn.init.ones_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        for head in (self.head_s8, self.head_s16, self.head_s32):
            nn.init.constant_(head.prediction.bias[4], -4.0)

    def forward(self, images: Tensor) -> Tensor:
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("PrismFormer expects RGB input shaped [B, 3, H, W]")
        x = self.stem(images)
        x = self.stage2(x)
        p3 = self.stage3(x)
        p4 = self.stage4(p3)
        p5 = self.context(self.stage5(p4))

        t4 = self.fuse4(torch.cat((self.lat4(p4), F.interpolate(self.lat5(p5), size=p4.shape[-2:], mode="nearest")), 1))
        t3 = self.fuse3(torch.cat((self.lat3(p3), F.interpolate(t4, size=p3.shape[-2:], mode="nearest")), 1))
        n4 = self.pan4(torch.cat((t4, F.interpolate(t3, size=t4.shape[-2:], mode="nearest")), 1))
        n5 = self.pan5(torch.cat((p5, F.interpolate(n4, size=p5.shape[-2:], mode="nearest")), 1))
        return torch.cat((self.head_s8(t3), self.head_s16(n4), self.head_s32(n5)), dim=1)


def decode_predictions(raw: Tensor, confidence: float = 0.25) -> list[Tensor]:
    """Decode raw predictions to per-image [x1,y1,x2,y2,score,class] normalized boxes.

    This intentionally leaves NMS to the deployment/training caller so that
    the exact same decode semantics can be tested in Python and C++.
    """
    if raw.ndim != 3 or raw.shape[-1] < 6:
        raise ValueError("raw predictions must have shape [B, N, 5 + classes]")
    if not 0.0 <= confidence <= 1.0:
        raise ValueError("confidence must be in [0, 1]")
    decoded = raw.clone()
    centers = decoded[..., :2].sigmoid()
    sizes = decoded[..., 2:4].sigmoid()
    objectness = decoded[..., 4].sigmoid()
    class_scores = decoded[..., 5:].sigmoid()
    scores, labels = class_scores.max(dim=-1)
    scores = scores * objectness
    x1y1 = (centers - sizes / 2).clamp(0, 1)
    x2y2 = (centers + sizes / 2).clamp(0, 1)
    boxes = torch.cat((x1y1, x2y2, scores.unsqueeze(-1), labels.to(raw.dtype).unsqueeze(-1)), dim=-1)
    return [boxes[i][boxes[i, :, 4] >= confidence] for i in range(raw.shape[0])]
