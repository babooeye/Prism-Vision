# Prism Vision development roadmap

This roadmap distinguishes automated checks from completed product validation.

## Immediate engineering gates

1. Keep the complete source tree and meaningful Git history backed up in GitHub.
2. Run PrismFormer unit, data-integrity, reproducibility, and synthetic smoke tests in GitHub Actions.
3. Compile the native C++20 application on Windows x64 with the pinned vcpkg dependencies.
4. Resolve compiler, linker, packaging, and runtime defects found by CI.
5. Verify ONNX export and C++ runtime I/O compatibility using a randomly initialized test checkpoint. This is an integration test, not model training or an accuracy claim.

## Dataset and training gates

1. Download a manageable Open Images V7 subset with official per-image image-information metadata.
2. Audit readability, annotation consistency, class-known masks, rights metadata, and train/validation duplicates.
3. Review image rights individually before using images for training. Metadata presence is not legal approval.
4. Run a short real-data training experiment on suitable CUDA hardware; record exact dataset fingerprint, class taxonomy, configuration, hardware, and checkpoint hashes.
5. Inspect per-class precision/recall and false positives/negatives; improve data and architecture based on evidence.
6. Scale training only after the small experiment is stable and useful.

## Release gates

- A Windows portable package starts on a clean machine without Python installed.
- No Python runtime or training dependencies are required for live inference.
- PrismFormer ONNX and class metadata load correctly in the native app.
- Camera/video tests, memory/latency benchmarks, and color calibration are documented.
- Model card reports actual training data, evaluation methodology, limitations, and measured results.

## Explicitly not complete yet

No real Open Images training, trained deployment weights, ONNX export validation, Windows build, calibrated color test, or target-device performance benchmark is claimed by this roadmap.
