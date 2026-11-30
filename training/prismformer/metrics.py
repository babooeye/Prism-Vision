"""Small dependency-light mAP@0.50 evaluator for PrismFormer validation."""
from __future__ import annotations

import torch
from torch import Tensor

from .model import decode_predictions


def box_iou_xyxy(a: Tensor, b: Tensor) -> Tensor:
    if a.numel() == 0 or b.numel() == 0:
        return torch.zeros((a.shape[0], b.shape[0]), device=a.device)
    top_left = torch.maximum(a[:, None, :2], b[None, :, :2])
    bottom_right = torch.minimum(a[:, None, 2:], b[None, :, 2:])
    intersection = (bottom_right - top_left).clamp_min(0).prod(-1)
    area_a = (a[:, 2:] - a[:, :2]).clamp_min(0).prod(-1)
    area_b = (b[:, 2:] - b[:, :2]).clamp_min(0).prod(-1)
    return intersection / (area_a[:, None] + area_b[None, :] - intersection).clamp_min(1e-9)


def _nms(boxes: Tensor, scores: Tensor, threshold: float) -> Tensor:
    order = scores.argsort(descending=True)
    kept: list[Tensor] = []
    while order.numel():
        current = order[0]
        kept.append(current)
        if order.numel() == 1:
            break
        overlaps = box_iou_xyxy(boxes[current].reshape(1, 4), boxes[order[1:]])[0]
        order = order[1:][overlaps <= threshold]
    return torch.stack(kept) if kept else torch.empty(0, dtype=torch.long, device=boxes.device)


def _ap101(recall: Tensor, precision: Tensor) -> float:
    recall_points = torch.linspace(0, 1, 101, device=recall.device)
    interpolated = torch.stack([
        precision[recall >= point].max() if (recall >= point).any()
        else torch.zeros((), device=recall.device)
        for point in recall_points
    ])
    return float(interpolated.mean())


@torch.no_grad()
def evaluate_map50(model, loader, num_classes: int, device, *, image_size: int,
                   confidence: float = 0.001, nms_threshold: float = 0.5) -> dict:
    """Evaluate class-aware AP@0.50; classes without validation GT are excluded."""
    model.eval()
    detections: dict[int, list[tuple[float, int, Tensor]]] = {c: [] for c in range(num_classes)}
    ground_truth: dict[int, dict[int, list[Tensor]]] = {c: {} for c in range(num_classes)}
    image_index = 0

    for images, targets in loader:
        raw = model(images.to(device))
        decoded = decode_predictions(raw, confidence=confidence)
        for batch_index, (prediction, target) in enumerate(zip(decoded, targets)):
            for class_id in range(num_classes):
                selected = prediction[prediction[:, 5].long() == class_id]
                if selected.numel():
                    keep = _nms(selected[:, :4], selected[:, 4], nms_threshold)
                    for item in selected[keep]:
                        detections[class_id].append((float(item[4]), image_index, item[:4].cpu()))
                class_targets = target[target[:, 4].long() == class_id]
                if class_targets.numel():
                    boxes = class_targets[:, :4]
                    xy1 = boxes[:, :2] - boxes[:, 2:] / 2
                    xy2 = boxes[:, :2] + boxes[:, 2:] / 2
                    ground_truth[class_id][image_index] = torch.cat((xy1, xy2), dim=1).cpu()
            image_index += 1

    per_class: dict[int, float] = {}
    for class_id in range(num_classes):
        gt_by_image = ground_truth[class_id]
        total_gt = sum(len(boxes) for boxes in gt_by_image.values())
        if total_gt == 0:
            continue
        matched = {key: torch.zeros(len(value), dtype=torch.bool) for key, value in gt_by_image.items()}
        ranked = sorted(detections[class_id], key=lambda item: item[0], reverse=True)
        true_positive = torch.zeros(len(ranked))
        false_positive = torch.zeros(len(ranked))
        for index, (_, image_id, box) in enumerate(ranked):
            gt = gt_by_image.get(image_id)
            if gt is None:
                false_positive[index] = 1
                continue
            overlaps = box_iou_xyxy(box.reshape(1, 4), gt)[0]
            best = int(overlaps.argmax())
            if float(overlaps[best]) >= 0.5 and not matched[image_id][best]:
                true_positive[index] = 1
                matched[image_id][best] = True
            else:
                false_positive[index] = 1
        tp = true_positive.cumsum(0)
        fp = false_positive.cumsum(0)
        recall = tp / total_gt
        precision = tp / (tp + fp).clamp_min(1e-9)
        per_class[class_id] = _ap101(recall, precision) if ranked else 0.0

    return {
        "map50": sum(per_class.values()) / len(per_class) if per_class else 0.0,
        "per_class_ap50": per_class,
        "evaluated_classes": len(per_class),
    }
