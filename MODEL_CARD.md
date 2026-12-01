# PrismFormer model card

## Summary

PrismFormer is the original detection architecture developed for Prism Vision. It is initialized from random weights. It is not a fine-tune, wrapper, teacher/student model, or distillation of a pretrained detector.

## Architecture and interface

- CSP-style convolutional backbone with stride-8, stride-16, and stride-32 feature maps.
- Learned 2D positional projection and multi-head self-attention at the deepest feature level.
- Top-down feature pyramid fusion and bottom-up path aggregation.
- Three independent dense detection heads.
- Input: RGB float tensor `[B, 3, H, W]`, values in `[0, 1]`, dimensions divisible by 32.
- Output: raw `[B, N, 5 + C]`; each candidate contains normalized `cx, cy, width, height` logits, objectness logit, and class logits.

## Training

The repository includes a COCO-format trainer with a strict per-image provenance gate. Training images must have an explicit human-reviewed `training_use_approved=yes` record and source URL/license metadata. The validation pipeline does not use random augmentation. Checkpoints are atomically saved and include model, optimizer, scheduler, class mapping, configuration, losses, and mAP@0.50.

The current assignment algorithm selects nearest feature-grid centers independently at all three scales. It is a deliberately transparent baseline; further tuning must be driven by real-data evaluation.

## Evaluation

CPU unit tests cover tensor shapes, finite loss, gradients at every feature scale, target validation, data provenance checks, and metric calculations. An ONNX export/ONNX Runtime parity test is included in CI. These checks do not establish object-detection accuracy.

## Data and weights status

No real dataset has been approved or trained on for this repository. No trained checkpoint or production model weights are distributed. No mAP, precision, recall, FPS, or memory-performance claim is made.

## Intended use and limitations

The intended use is local camera/video object detection and visual tracking inside Prism Vision. The initial model and app are alpha engineering work, not safety-critical perception. Performance across classes, lighting, camera sensors, occlusion, motion blur, and unusual viewpoints is unknown. Color labels are approximate and require camera/lighting calibration for dependable measurements.

## Licensing

New versions distributed by the project are proprietary under the repository's [LICENSE](LICENSE). Earlier copies distributed under MIT remain governed by the MIT permissions already granted for those copies. This project license does not grant rights to external datasets, images, annotations, trademarks, or third-party dependencies. Any future weight release requires documented source provenance, rights review, dataset fingerprinting, and a reproducible evaluation report.
