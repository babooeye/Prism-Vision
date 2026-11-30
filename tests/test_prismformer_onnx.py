from __future__ import annotations

import pytest
torch = pytest.importorskip("torch")
onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")

from prismformer.model import PrismFormer, PrismFormerConfig


def test_prismformer_onnx_export_matches_cpu_output(tmp_path):
    torch.manual_seed(23)
    model = PrismFormer(PrismFormerConfig(num_classes=2, width=0.25, depth=0.5)).eval()
    sample = torch.rand(1, 3, 64, 64)
    path = tmp_path / "prismformer.onnx"
    torch.onnx.export(
        model, sample, path, input_names=["images"], output_names=["predictions"],
        dynamic_axes={"images": {0: "batch", 2: "height", 3: "width"},
                      "predictions": {0: "batch", 1: "candidates"}},
        opset_version=17, do_constant_folding=True,
    )
    graph = onnx.load(path)
    onnx.checker.check_model(graph)
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    actual = session.run(["predictions"], {"images": sample.numpy()})[0]
    with torch.no_grad():
        expected = model(sample).numpy()
    assert actual.shape == expected.shape
    import numpy as np
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)


def test_export_class_names_are_written_as_lines(tmp_path):
    from prismformer.export_onnx import main
    import sys

    model = PrismFormer(PrismFormerConfig(num_classes=2, width=0.25, depth=0.5))
    checkpoint = tmp_path / "checkpoint.pt"
    torch.save({
        "model_state_dict": model.state_dict(),
        "class_names": ["red fox", "blue jay"],
        "config": {"num_classes": 2, "width": 0.25, "depth": 0.5},
    }, checkpoint)
    output = tmp_path / "export" / "prismformer.onnx"
    argv = ["export_onnx", "--checkpoint", str(checkpoint), "--output", str(output),
            "--classes", "2", "--size", "64", "--width", "0.25", "--depth", "0.5"]
    old_argv = sys.argv
    try:
        sys.argv = argv
        main()
    finally:
        sys.argv = old_argv
    assert (output.parent / "classes.txt").read_text(encoding="utf-8").splitlines() == [
        "red fox", "blue jay"
    ]
