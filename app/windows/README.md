# Native Windows application

This is the first native C++20 desktop shell for Prism Vision. It captures a
camera stream with OpenCV, runs the custom PrismFormer ONNX output contract
through ONNX Runtime, applies confidence filtering and class-agnostic NMS, and
renders detections in a Win32 window.

## Build

Install Visual Studio 2022 C++ tools and vcpkg, then configure:

```powershell
cmake -S . -B build -A x64 -DCMAKE_TOOLCHAIN_FILE="$env:VCPKG_ROOT/scripts/buildsystems/vcpkg.cmake"
cmake --build build --config Release
```

Place a validated `prismformer.onnx` and optional `classes.txt` beside the
executable. Alternatively pass the ONNX path as the application's command-line
argument. The camera is opened at device index 0.

## Important limitations

This is an initial integration shell, not a finished installer or performance
claim. It currently uses a square resize (no letterbox), class-agnostic NMS,
a single camera index, and synchronous inference on the UI timer. These are
known engineering simplifications to replace before release. The app requires
a trained and parity-validated PrismFormer export; no random or pretrained
weights are bundled.
