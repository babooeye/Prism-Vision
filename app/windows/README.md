# Native Windows application

Prism Vision is a native C++20 Win32 desktop application. It does not require a
Python installation at runtime.

## Current alpha features

- File menu opens a file picker for a PrismFormer ONNX model.
- File menu starts and stops camera device index 0.
- Camera preview remains on the UI thread while a dedicated worker performs
  inference on the newest available frame (older pending frames are replaced).
- Class-aware non-maximum suppression, temporal tracking, and approximate
  color labels using CIELAB/CIEDE2000.
- Session-only appearance memory: HSV color histograms plus a normalized
  low-resolution luminance signature help reconnect a recently missing object
  when its visual appearance is similar and the match is unambiguous.
- Track boxes are smoothed over time; recently missing tracks are retained for
  up to 60 inference updates. Appearance memory is cleared when the camera
  session stops or the model is reloaded.
- Optional `classes.txt` beside the ONNX model supplies display names, one
  class per line. If absent, generic class IDs are shown.
- A model may also be bundled at `models/prismformer.onnx` beside the
  executable; otherwise select it from the File menu.

## Build

Install Visual Studio 2022 C++ tools and vcpkg, then configure:

```powershell
cmake -S . -B build -A x64 -DCMAKE_TOOLCHAIN_FILE="$env:VCPKG_ROOT/scripts/buildsystems/vcpkg.cmake"
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
cmake --install build --config Release --prefix package
```

The GitHub Actions Windows workflow builds, runs native tests, stages the
portable package, and uploads it as the `PrismVision-Windows-x64` workflow
artifact for 14 days. It is not a signed installer or a GitHub Release.

## Model contract

The app expects one RGB NCHW input and one output tensor shaped
`[1, candidates, 5 + classes]`, with the raw PrismFormer logits described in
[the model documentation](../../training/prismformer/README.md). The ONNX
export must be parity-validated against PyTorch. The app currently uses a
square 640x640 resize and CPU ONNX Runtime execution.

## Limitations and release gates

This is an alpha shell, not a production release. Appearance matching is a
lightweight visual heuristic, not a learned re-identification embedding. It
cannot reliably follow an object through major appearance changes, clothing
changes, long absences, or different camera sessions; ambiguous matches are
left unmatched rather than forcing an identity switch. No face recognition or
persistent person identity database is implemented. Only camera index 0 is
available; there is no GPU provider selector, letterbox transform, threshold
configuration, installer, code signing, or clean-machine validation yet.
The starter color palette is not a calibrated colorimeter: white balance,
sensor response, lighting, and display profiles can shift results.

No trained PrismFormer weights are included. Until a rights-reviewed dataset
has been approved, trained, and evaluated, the app can preview camera video
but cannot provide meaningful object detection. A successful CI build proves
compilation and native regression tests, not model accuracy or runtime
performance.
