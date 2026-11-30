# PrismFormer

PrismFormer is the custom, from-scratch detector planned for Prism Vision. The
implementation in this directory uses no pretrained backbone, teacher model,
distillation, or third-party detector.

## Architecture

- CSP-style convolutional feature extraction at strides 8, 16, and 32.
- A multi-head global token mixer at the deepest feature level.
- Top-down feature pyramid fusion followed by bottom-up path aggregation.
- Independent dense detection heads at all three scales.
- Explicit raw output contract: `[batch, candidates, 5 + classes]`, with
  `(cx, cy, w, h, objectness, class logits)` per candidate.

The model initializes all trainable parameters itself. It expects RGB float
images in `[0, 1]`. Input height and width should be divisible by 32.

## Training loss

`loss.py` provides objectness, multi-label classification, and box-overlap
terms. The initial assignment is deterministic nearest-center top-k matching.
This is a baseline assignment algorithm requiring measured evaluation and
likely refinement before any production accuracy claim.

## Training

The trainer consumes COCO-format train/validation annotations and the provenance CSV produced by the Open Images helper. Each training image must have an explicit human-reviewed `training_use_approved=yes` manifest entry with source URL and license metadata. Validation images require source metadata but are not required to be marked as training-approved.

Install `training/requirements.txt`, then run:

```bash
python -m training.prismformer.train \\
  --dataset-root /path/to/dataset \\
  --train-annotations /path/to/train.json \\
  --validation-annotations /path/to/validation.json \\
  --provenance /path/to/image_provenance.csv \\
  --epochs 50 --batch-size 8 --image-size 640
```

COCO `file_name` paths are relative to `--dataset-root`. Checkpoints are atomically replaced after each epoch and contain model/optimizer/scheduler state, class mapping, configuration, train/validation losses, validation mAP@0.50, and per-class AP. Treat these metrics as meaningful only when the dataset is representative, rights-reviewed, and the evaluation split is held out; CI tests alone do not establish accuracy.

## ONNX

Export a strict state-dict checkpoint with:

```bash
python -m training.prismformer.export_onnx --checkpoint checkpoint.pt --output prismformer.onnx --classes 20 --size 640
```

Run from the repository root with PyTorch and ONNX installed. The exported
graph is an interchange artifact, not a trained model by itself. Validate
numerical parity and runtime behavior with ONNX Runtime before packaging.

## Status

Architecture and loss source are present; this does not imply trained weights,
real-data accuracy, or a production-ready model. Those require dataset review,
training, validation, and reproducible benchmarks.
