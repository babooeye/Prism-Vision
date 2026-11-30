"""PrismFormer training loss.

Targets are a list per image of float tensors [objects, 5] containing normalized
(cx, cy, width, height, class_id). Assignment uses the closest prediction center
at each feature stride with a bounded candidate count; this is a transparent,
deterministic starter assignment strategy, not a claim of optimal matching.
"""
from __future__ import annotations

import torch
from torch import Tensor
import torch.nn.functional as F


def _box_iou_xywh(a: Tensor, b: Tensor) -> Tensor:
    a_xy1, a_xy2 = a[:, :2] - a[:, 2:] / 2, a[:, :2] + a[:, 2:] / 2
    b_xy1, b_xy2 = b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2
    intersection = (torch.minimum(a_xy2, b_xy2) - torch.maximum(a_xy1, b_xy1)).clamp_min(0).prod(-1)
    area_a = a[:, 2:].clamp_min(0).prod(-1)
    area_b = b[:, 2:].clamp_min(0).prod(-1)
    return intersection / (area_a + area_b - intersection).clamp_min(1e-8)


def prismformer_loss(
    raw: Tensor,
    targets: list[Tensor],
    num_classes: int,
    *,
    image_size: int = 640,
    strides: tuple[int, ...] = (8, 16, 32),
    candidates_per_object: int = 10,
) -> dict[str, Tensor]:
    """Compute objectness, classification and box losses with finite empty-target behavior."""
    if raw.ndim != 3 or raw.shape[-1] != 5 + num_classes:
        raise ValueError("raw shape must be [B, N, 5 + num_classes]")
    if len(targets) != raw.shape[0]:
        raise ValueError("one target tensor is required per image")
    if image_size <= 0 or candidates_per_object < 1:
        raise ValueError("image_size and candidates_per_object must be positive")
    if not strides or any(stride <= 0 for stride in strides) or image_size % max(strides):
        raise ValueError("image_size must be divisible by the largest positive stride")

    per_scale = [(image_size // stride) ** 2 for stride in strides]
    if sum(per_scale) != raw.shape[1]:
        raise ValueError(f"prediction count {raw.shape[1]} does not match configured strides {strides}")
    device = raw.device
    object_targets = torch.zeros(raw.shape[:2], device=device, dtype=raw.dtype)
    class_targets = torch.zeros((*raw.shape[:2], num_classes), device=device, dtype=raw.dtype)
    box_terms: list[Tensor] = []

    scale_centers: list[Tensor] = []
    scale_offsets: list[int] = []
    offset = 0
    for stride, count in zip(strides, per_scale):
        side = image_size // stride
        yy, xx = torch.meshgrid(
            torch.arange(side, device=device, dtype=raw.dtype) + 0.5,
            torch.arange(side, device=device, dtype=raw.dtype) + 0.5,
            indexing="ij",
        )
        scale_centers.append(torch.stack((xx.reshape(-1) / side, yy.reshape(-1) / side), -1))
        scale_offsets.append(offset)
        offset += count

    for batch_index, target in enumerate(targets):
        target = target.to(device=device, dtype=raw.dtype)
        if target.numel() == 0:
            continue
        if target.ndim != 2 or target.shape[1] != 5:
            raise ValueError("each target must have shape [objects, 5]")
        if not torch.isfinite(target).all():
            raise ValueError("targets must be finite")
        boxes, classes = target[:, :4], target[:, 4].long()
        if not torch.equal(target[:, 4], classes.to(target.dtype)):
            raise ValueError("target class IDs must be integers")
        if (boxes[:, 2:] <= 0).any() or (boxes < 0).any() or (boxes > 1).any():
            raise ValueError("normalized target boxes must be within [0,1] and have positive size")
        if (classes < 0).any() or (classes >= num_classes).any():
            raise ValueError("target class index is outside configured class range")
        for object_index in range(boxes.shape[0]):
            for centers, scale_offset in zip(scale_centers, scale_offsets):
                distances = torch.cdist(boxes[object_index:object_index + 1, :2], centers)[0]
                k = min(candidates_per_object, centers.shape[0])
                indices = distances.topk(k, largest=False).indices + scale_offset
                object_targets[batch_index, indices] = 1
                class_targets[batch_index, indices, classes[object_index]] = 1
                predicted = raw[batch_index, indices, :4].sigmoid()
                repeated_target = boxes[object_index].expand_as(predicted)
                iou = _box_iou_xywh(predicted, repeated_target)
                box_terms.append(1 - iou.mean())

    positive_count = object_targets.sum()
    negative_count = object_targets.numel() - positive_count
    positive_weight = (negative_count / positive_count.clamp_min(1.0)).clamp(1.0, 50.0)
    obj_loss = F.binary_cross_entropy_with_logits(
        raw[..., 4], object_targets, pos_weight=positive_weight
    )
    positive = object_targets.bool()
    if positive.any():
        cls_loss = F.binary_cross_entropy_with_logits(raw[..., 5:][positive], class_targets[positive])
    else:
        cls_loss = raw[..., 5:].sum() * 0.0
    box_loss = torch.stack(box_terms).mean() if box_terms else raw[..., :4].sum() * 0.0
    total = 5.0 * box_loss + cls_loss + obj_loss
    return {"total": total, "box": box_loss, "classification": cls_loss, "objectness": obj_loss}
