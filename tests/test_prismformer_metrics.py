import torch

from prismformer.metrics import box_iou_xyxy, _ap101


def test_iou_and_interpolated_ap_for_perfect_prediction():
    boxes = torch.tensor([[0.1, 0.1, 0.9, 0.9]])
    assert torch.allclose(box_iou_xyxy(boxes, boxes), torch.ones((1, 1)))
    recall = torch.tensor([1.0])
    precision = torch.tensor([1.0])
    assert _ap101(recall, precision) == 1.0


def test_iou_is_zero_for_disjoint_boxes():
    a = torch.tensor([[0.0, 0.0, 0.2, 0.2]])
    b = torch.tensor([[0.8, 0.8, 1.0, 1.0]])
    assert box_iou_xyxy(a, b).item() == 0.0
