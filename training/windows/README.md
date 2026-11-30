# Windows trainer quick start

The repository-root `TRAINER_SETUP.bat` and `TRAINER_START.bat` provide a simple local setup and launch path for PrismFormer training.

## Setup

1. Install 64-bit Python 3.11 on Windows. During installation, enable the Python Launcher (`py`).
2. Make sure the repository is on a drive with enough free space for the environment, dataset, and checkpoints.
3. Double-click `TRAINER_SETUP.bat`.
4. Choose the CUDA 12.1 PyTorch build to attempt NVIDIA GPU training, or CPU-only for compatibility. The setup prints whether PyTorch can actually see CUDA. A CUDA wheel does not guarantee that an older GPU/driver is supported; if CUDA is unavailable, rerun setup and choose CPU-only or troubleshoot the NVIDIA driver/build compatibility.
5. Double-click `TRAINER_START.bat` to enter dataset paths and training settings.

Setup creates `.venv` inside the repository and installs the packages in `training/requirements.txt`. It does not install Python system-wide, download datasets, approve image licenses, or start training. The `.venv/` directory is local and should not be committed to Git.

## Dataset requirements

Provide an existing COCO-format dataset root, training annotations JSON, validation annotations JSON, and the reviewed provenance CSV. Every training image needs a matching row with non-empty `original_url` and `license_url`, and a human-reviewed `training_use_approved=yes`. Validation images need source metadata but do not need training approval. Training and validation images must not overlap.

The launcher defaults to batch size 1 and image size 320 as a conservative starting point for older hardware. These are prompts, not a promise that the GTX 960M can fit every model/configuration. If CUDA reports out-of-memory, stop and retry with a smaller image size or CPU; do not assume training is running on the GPU just because the CUDA wheel installed.

## Checkpoints and resume

The default checkpoint is `artifacts/prismformer.pt`. The trainer writes an atomic checkpoint after each completed epoch. Choose resume when restarting from that checkpoint. Keep the dataset and class mapping unchanged when resuming.

## Notes

- This is a trainer setup/launcher, not a trained model or a Windows Prism Vision application installer.
- It uses the existing PyTorch trainer; the native Windows application remains C++ and does not require Python.
- No dataset is bundled. Only use images whose training rights have been reviewed.
