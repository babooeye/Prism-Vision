"""Export a randomly initialized or trained PrismFormer checkpoint to ONNX."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .model import PrismFormer, PrismFormerConfig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--classes", type=int, required=True)
    parser.add_argument("--size", type=int, default=640)
    parser.add_argument("--width", type=float, default=0.5)
    parser.add_argument("--depth", type=float, default=0.5)
    args = parser.parse_args()
    if args.size < 64 or args.size % 32:
        parser.error("--size must be >=64 and divisible by 32")
    model = PrismFormer(PrismFormerConfig(num_classes=args.classes, width=args.width, depth=args.depth))
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state, strict=True)
    if "config" in checkpoint:
        saved = checkpoint["config"]
        if saved.get("num_classes") != args.classes or saved.get("width") != args.width or saved.get("depth") != args.depth:
            parser.error("export arguments do not match checkpoint architecture configuration")
    class_names = checkpoint.get("class_names")
    if class_names is not None:
        if len(class_names) != args.classes:
            parser.error("checkpoint class-name count does not match --classes")
        (args.output.parent / "classes.txt").write_text("\\n".join(class_names) + "\\n", encoding="utf-8")
    model.eval()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sample = torch.zeros(1, 3, args.size, args.size, dtype=torch.float32)
    torch.onnx.export(
        model, sample, args.output, input_names=["images"], output_names=["predictions"],
        dynamic_axes={"images": {0: "batch", 2: "height", 3: "width"},
                      "predictions": {0: "batch", 1: "candidates"}},
        opset_version=17, do_constant_folding=True,
    )
    print(f"Exported {args.output} (opset 17). Validate with ONNX Runtime before deployment.")


if __name__ == "__main__":
    main()
