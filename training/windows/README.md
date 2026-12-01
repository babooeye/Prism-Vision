# Windows trainer quick start

The Windows trainer has two launch paths:

- **TRAINER_START.bat** — unattended, config-driven run. No runtime questions; lower-priority training process, persistent logs, automatic checkpoint resume.
- **TRAINER_START_GUIDED.bat** — the original interactive developer launcher for changing run settings.

## Setup

1. Install 64-bit Python 3.11 on Windows and enable the Python Launcher (`py`).
2. Put the repository on a drive with room for the virtual environment, dataset, and checkpoints.
3. Double-click `TRAINER_SETUP.bat`.
4. Choose the CUDA 12.1 PyTorch build to attempt NVIDIA GPU training, or CPU-only for compatibility. The launcher runs a real CUDA allocation/kernel test and falls back to CPU if it fails. An older GTX 960M may not work with a current CUDA wheel.
5. Configure the four dataset paths in `training/windows/default_run.json` if your dataset is stored somewhere else.
6. Double-click `TRAINER_START.bat`. It does not ask questions.

## Unattended run behavior

- Reads `training/windows/default_run.json`; defaults are 30 epochs, batch size 1, 320px input, and four CPU threads.
- Checks dataset paths before starting. If the dataset is missing, exits clearly without training on fabricated or empty data.
- Selects CUDA only after a real allocation/kernel smoke test; otherwise selects CPU.
- Starts the training subprocess at Windows **BelowNormal** priority to keep the laptop more responsive for homework.
- Writes `artifacts/runs/<run-id>/training.log`, `run_config.json`, and GPU telemetry when `nvidia-smi` is available.
- Automatically resumes from `artifacts/prismformer.pt` when the checkpoint exists and the config allows it.
- The model saves an atomic checkpoint after every completed epoch. Ctrl+C stops the run; the last completed epoch remains available.

Keep the laptop plugged in and awake. Minimize the trainer window rather than closing it; closing the lid or allowing Windows to sleep will interrupt training. Do not delete the dataset or checkpoint while a run is active.

## Dataset requirements — important

No real-world dataset is bundled yet. A valid dataset must contain COCO-format training and validation annotation JSON files, image files under the dataset root, and a reviewed `provenance.csv`. Every training image must have a matching row with non-empty `original_url` and `license_url`, plus `training_use_approved=yes`. Validation images need source metadata but do not need training approval. Train and validation images must not overlap.

The current trainer refuses missing files and unapproved training images. Do not mark images approved unless you have checked their source and license. A synthetic smoke-test dataset, if added later, must remain explicitly separate from real model training.

## Current limits

- This is a developer trainer, not a trained model or a Prism Vision application installer.
- No pretrained weights or external detector are used; PrismFormer initializes from scratch.
- A successful setup or CI run does not establish accuracy. Representative training and held-out evaluation are still required.
- GPU telemetry depends on the NVIDIA driver exposing `nvidia-smi`; training can continue without it.
