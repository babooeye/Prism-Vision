# Windows trainer quick start

The repository-root `TRAINER_SETUP.bat` and `TRAINER_START.bat` provide a guided local setup and developer launcher for PrismFormer.

## Setup

1. Install 64-bit Python 3.11 on Windows. Enable the Python Launcher (`py`).
2. Put the repository on a drive with enough room for the virtual environment, dataset, and checkpoints.
3. Double-click `TRAINER_SETUP.bat`.
4. Choose the CUDA 12.1 PyTorch build to attempt NVIDIA GPU training, or CPU-only for compatibility. The GTX 960M is an older GPU: the launcher performs a real CUDA allocation/kernel smoke test and selects CUDA only if it passes. A CUDA wheel alone does not prove GPU compatibility.
5. Double-click `TRAINER_START.bat`.

Setup creates `.venv` inside the repository. It does not download datasets, approve image licenses, or start training. The final native Prism Vision application does not require Python.

## What the launcher does

- Reports Python, PyTorch, CUDA build, GPU name, compute capability, and VRAM.
- Runs a CUDA allocation/kernel smoke test before choosing the device; falls back to CPU if CUDA is unavailable or the test fails.
- Validates dataset, annotation, and provenance paths before starting.
- Prompts for epochs, batch size, image size, learning rate, model width/depth, seed, checkpoint path, and resume.
- Streams epoch loss and validation mAP output to the console while writing the same output to a durable log.
- Saves a timestamped `artifacts/runs/<run-id>/run_config.json` and `training.log` for reproducibility and debugging.
- When `nvidia-smi` is available, samples GPU temperature, utilization, and VRAM usage every 10 seconds into `gpu_telemetry.csv`.
- Uses unbuffered Python output so epoch metrics are not held in a console buffer.

## Dataset requirements

Provide an existing COCO-format dataset root, training annotations JSON, validation annotations JSON, and reviewed provenance CSV. Every training image needs a matching row with non-empty `original_url` and `license_url`, and a human-reviewed `training_use_approved=yes`. Validation images need source metadata but do not need training approval. Train and validation images must not overlap.

The launcher defaults to batch size 1 and image size 320 as conservative starting points for older hardware. These are starting values, not a guarantee the model fits. If CUDA reports out-of-memory, stop and retry with a smaller batch/image size or CPU.

## Checkpoints and recovery

The default checkpoint is `artifacts/prismformer.pt`. The trainer writes an atomic checkpoint after each completed epoch. Select resume to continue from that checkpoint. Keep the dataset and class mapping unchanged when resuming. Run logs and configs are separate from model checkpoints and are not a substitute for backing up the checkpoint itself.

## Current limits

- This is a developer trainer, not a trained model or a Prism Vision application installer.
- Metrics are reported at epoch boundaries, not as per-batch dashboard graphs.
- GPU telemetry depends on the NVIDIA driver exposing `nvidia-smi`; if it is unavailable, training still runs and the launcher reports that telemetry could not be collected.
- No dataset is bundled. Only use images whose training rights have been reviewed.
- A successful setup or CI run does not establish model accuracy; representative training and held-out evaluation are still required.
