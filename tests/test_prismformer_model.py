from __future__ import annotations

import pytest
torch = pytest.importorskip("torch")

from prismformer.model import PrismFormer, PrismFormerConfig, decode_predictions
from prismformer.loss import prismformer_loss


def test_prismformer_output_contract_and_gradients():
    torch.manual_seed(7)
    model = PrismFormer(PrismFormerConfig(num_classes=3, width=0.25, depth=0.5))
    images = torch.rand(2, 3, 64, 64)
    predictions = model(images)
    assert predictions.shape == (2, 84, 8)
    assert torch.isfinite(predictions).all()
    losses = prismformer_loss(
        predictions,
        [torch.tensor([[0.5, 0.5, 0.2, 0.3, 1.0]]), torch.empty((0, 5))],
        num_classes=3,
        image_size=64,
    )
    assert set(losses) == {"total", "box", "classification", "objectness"}
    assert all(torch.isfinite(value) for value in losses.values())
    losses["total"].backward()
    for head in (model.head_s8, model.head_s16, model.head_s32):
        assert head.prediction.weight.grad is not None
        assert head.prediction.weight.grad[:4].abs().sum() > 0


def test_prismformer_decode_is_bounded_and_class_aware():
    raw = torch.zeros(1, 2, 7)
    raw[0, 0, 5] = 3.0
    raw[0, 1, 6] = 3.0
    decoded = decode_predictions(raw, confidence=0.2)[0]
    assert decoded.shape == (2, 6)
    assert torch.all(decoded[:, :4] >= 0)
    assert torch.all(decoded[:, :4] <= 1)
    assert decoded[:, 5].tolist() == [0.0, 1.0]


def test_prismformer_rejects_invalid_input_shape():
    model = PrismFormer(PrismFormerConfig(num_classes=2, width=0.25))
    with pytest.raises(ValueError, match="RGB input"):
        model(torch.zeros(1, 1, 64, 64))


def test_loss_rejects_out_of_range_class():
    model = PrismFormer(PrismFormerConfig(num_classes=2, width=0.25))
    raw = model(torch.zeros(1, 3, 64, 64))
    with pytest.raises(ValueError, match="class index"):
        prismformer_loss(raw, [torch.tensor([[0.5, 0.5, 0.2, 0.2, 2.0]])], 2, image_size=64)
