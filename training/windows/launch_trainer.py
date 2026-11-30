"""Interactive Windows command launcher for PrismFormer training."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def ask(label: str, default: str | None = None) -> str:
    suffix = f" [{default}]" if default else ""
    value = input(f"{label}{suffix}: ").strip()
    return value or (default or "")


def main() -> int:
    print("\nPrism Vision | PrismFormer Trainer\n")
    print("This launcher only starts training after you provide an existing COCO dataset and reviewed provenance CSV.")
    print("Training images must have training_use_approved=yes in that CSV.\n")
    dataset = ask("Dataset root folder")
    train_json = ask("Training COCO annotations JSON")
    val_json = ask("Validation COCO annotations JSON")
    provenance = ask("Reviewed provenance CSV")
    if not all((dataset, train_json, val_json, provenance)):
        print("All four paths are required. Nothing was started.")
        return 2

    paths = [Path(p).expanduser() for p in (dataset, train_json, val_json, provenance)]
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        print("These paths do not exist:")
        for path in missing:
            print(f"  - {path}")
        return 2

    epochs = ask("Epochs", "50")
    batch = ask("Batch size (start small on older GPUs)", "1")
    image_size = ask("Image size (must be divisible by 32)", "320")
    output = ask("Checkpoint output", "artifacts/prismformer.pt")
    resume = ask("Resume from existing checkpoint? (y/N)", "N").lower() in {"y", "yes"}

    command = [
        sys.executable, "-m", "training.prismformer.train",
        "--dataset-root", str(paths[0]),
        "--train-annotations", str(paths[1]),
        "--validation-annotations", str(paths[2]),
        "--provenance", str(paths[3]),
        "--epochs", epochs,
        "--batch-size", batch,
        "--image-size", image_size,
        "--output", output,
    ]
    if resume:
        command.append("--resume")
    print("\nStarting PrismFormer training. Keep this window open.")
    print("Checkpoint:", output)
    print("Stop safely with Ctrl+C; the last completed epoch checkpoint remains saved.\n")
    return subprocess.call(command, cwd=ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
