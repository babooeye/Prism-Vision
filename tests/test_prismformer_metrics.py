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



def test_evaluator_reports_perfect_map_for_exact_detection():
    class PerfectDetector(torch.nn.Module):
        def forward(self, images):
            return torch.tensor([[[0.0, 0.0, 0.0, 0.0, 10.0, 10.0]]], device=images.device).expand(images.shape[0], -1, -1)

    from prismformer.metrics import evaluate_map50
    images = torch.zeros(1, 3, 64, 64)
    targets = [torch.tensor([[0.5, 0.5, 0.5, 0.5, 0.0]])]
    result = evaluate_map50(PerfectDetector(), [(images, targets)], 1, "cpu", image_size=64)
    assert result["evaluated_classes"] == 1
    assert result["map50"] == 1.0
