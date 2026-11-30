# Prism Vision development roadmap

## Implemented in the current repository

- Original PrismFormer detector architecture with CSP-style multi-scale features, learned 2D positional attention, feature-pyramid fusion, and three detection heads.
- Explicit raw prediction contract, decode path, multi-scale objectness/class/box loss, and per-scale nearest-center assignment.
- Provenance-gated COCO training loader, deterministic validation transforms, atomic resumable checkpoints, and class-aware mAP@0.50 evaluator.
- ONNX export entry point and CPU numerical-parity test.
- Native C++20 Win32 camera/inference shell using OpenCV and ONNX Runtime.
- Native temporal IoU identity tracker and CIEDE2000 median color matcher, each with C++ regression tests.
- Open Images source-metadata manifest builder with strict metadata mode and atomic output safety.

## Immediate engineering gates

1. Pass the Windows x64 CMake/vcpkg build and native CTest suite.
2. Pass the ONNX export, ONNX checker, and ONNX Runtime numerical-parity test.
3. Add stress tests for the bounded latest-frame inference worker and frame-shutdown lifecycle.
4. Replace square stretching with a documented letterbox transform and apply its exact inverse to detections.
5. Add camera selection, configurable thresholds, model/class metadata validation, and a clean portable package.
6. Add color calibration and an editable palette; current color names are approximate under uncontrolled lighting.
7. Restore the separately preserved complete project snapshot and Git history if that earlier source archive is still available.

## Dataset and training gates

1. Convert the chosen reviewed dataset into the documented COCO annotation format.
2. Require complete per-image provenance and human approval for training images.
3. Audit readability, annotation consistency, category mapping, train/validation duplicates, and rights.
4. Run a small real-data experiment on suitable hardware and retain dataset fingerprint, config, logs, checkpoint hashes, and hardware details.
5. Evaluate per-class AP, precision/recall, false positives/negatives, and failure cases; revise matching, augmentation, and architecture from evidence.
6. Scale training only after the small experiment is stable and useful.

## Release gates

- Windows app builds and starts on a clean machine without Python installed.
- Required native DLLs, ONNX model, and class metadata are packaged correctly.
- ONNX Runtime outputs match PyTorch within a documented tolerance.
- Camera/video tests, memory/latency benchmarks, and calibrated color tests are documented.
- Model card reports actual training data, rights review, evaluation methodology, limitations, and measured results.

## Not yet claimed

No real-data PrismFormer training, trained deployment weights, production accuracy, clean-machine installer, calibrated color accuracy, or target-device FPS/memory benchmark is claimed.
