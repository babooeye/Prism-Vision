# Prism Vision

Prism Vision is a native Windows desktop computer-vision application built around **PrismFormer**, an original detector architecture initialized randomly and trained only on reviewed data.

## Repository status

The repository now contains a custom PrismFormer architecture, multi-scale loss and assignment, provenance-gated COCO trainer, mAP@0.50 evaluator, ONNX export path, native C++20/Win32 inference shell, temporal IoU tracker, CIEDE2000 color matcher, Open Images provenance tooling, and automated tests. This is an active alpha implementation, not yet a finished release.

## Product boundaries

- Live desktop capture and inference: native C++20.
- Model development, training, tests, and export: Python is permitted.
- The final Windows app must not require Python.
- PrismFormer is trained from random initialization; no pretrained detector, teacher model, or distillation is used.
- ONNX is an interchange/deployment format only.


## Simple Windows trainer setup

For a guided local setup, install 64-bit Python 3.11 and double-click [`TRAINER_SETUP.bat`](TRAINER_SETUP.bat). Then double-click [`TRAINER_START.bat`](TRAINER_START.bat) to enter your COCO dataset and reviewed provenance paths. The setup offers CUDA 12.1 or CPU PyTorch and checks whether CUDA is actually available. It does not download data or start training. See the [Windows trainer guide](training/windows/README.md) for dataset requirements and troubleshooting.

## PrismFormer

See [MODEL_CARD.md](MODEL_CARD.md) for architecture, intended use, validation status, and current limitations.

See [the architecture and tensor contract](training/prismformer/README.md). The model combines CSP-style multi-scale convolutional features, deepest-level global attention, top-down/bottom-up feature fusion, and three detection heads. Its raw output is `[B, candidates, 5 + classes]`, with normalized center/size logits, objectness logits, and class logits.

The first loss implementation uses deterministic nearest-center top-k assignment. It is a measurable baseline, not a claim that matching or accuracy is production-optimal.

## Native Windows app

The native Win32 application now has a File menu for selecting a PrismFormer ONNX model, camera start/stop controls, a dedicated latest-frame inference worker, class-aware NMS, persistent IoU tracking, and CIEDE2000 color labels. See [Windows build instructions](app/windows/README.md). It remains an alpha: camera index 0 only, square image resize, CPU inference, and no trained weights are bundled. The Windows CI workflow stages a portable build artifact only after a successful build and native tests.

## Open Images provenance

`training/tools/build_openimages_provenance.py` joins official Open Images image-information CSVs to local exported images and preserves per-image source URL, landing page, stated license, author, and title. It deliberately does not approve training, redistribution, or commercial use automatically.

Use strict metadata mode before preparing a training manifest:

```bash
python training/tools/build_openimages_provenance.py \
  --dataset /path/to/open-images-export \
  --train-image-info /path/to/train-images.csv \
  --validation-image-info /path/to/validation-images.csv \
  --require-metadata
```

This verifies metadata coverage only. It does not inspect image bytes, verify licenses, or replace individual rights review.

## Validation status

- PrismFormer shape, decode, multi-scale gradient, loss, data-loader, metric, and ONNX Runtime parity tests run in CPU CI.
- Open Images provenance regression tests run in CI.
- Native Windows compilation and C++ tracker/color tests are in Windows CI. Real-data training, trained weights, full accuracy evaluation, calibrated color testing, and target-device performance measurements remain release gates.
- No real-data accuracy or FPS claim is made.

## License

New Prism Vision and PrismFormer versions distributed by the project are proprietary; see [LICENSE](LICENSE). No general permission to use, modify, redistribute, sublicense, or sell future proprietary releases is granted without prior written permission from the copyright holder(s). GitHub's own Terms of Service still allow users to view and fork this public repository through GitHub's platform.

Important: earlier versions and copies distributed with the MIT License remain subject to the MIT permissions already granted for those copies. Changing the repository license does not retroactively revoke those grants.

The project license does not cover third-party dependencies, datasets, images, annotations, or trademarks. Any trained weights require a separate provenance and rights review before redistribution or commercial use.
