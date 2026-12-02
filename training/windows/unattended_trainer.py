"""Non-interactive Windows runner for unattended PrismFormer training.

Reads a JSON config, validates required dataset files, preflights CUDA, writes
durable logs, and starts the training subprocess at high priority.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BELOW_NORMAL_PRIORITY_CLASS = 0x00004000


def resolve_path(value: str) -> Path:
    path = Path(value).expanduser()
    return (path if path.is_absolute() else ROOT / path).resolve()


def preflight(torch) -> str:
    print(f"Python {sys.version.split()[0]} | PyTorch {torch.__version__} | CUDA build {torch.version.cuda or 'CPU-only'}")
    if not torch.cuda.is_available():
        print("CUDA unavailable; selecting CPU.")
        return "cpu"
    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {torch.cuda.get_device_name(0)} | capability {props.major}.{props.minor} | VRAM {props.total_memory / 1024**3:.2f} GiB")
    try:
        probe = torch.randn((1, 3, 64, 64), device="cuda")
        (probe * probe).mean().item()
        torch.cuda.synchronize()
        del probe
        print("CUDA allocation/kernel test: PASS")
        return "cuda"
    except Exception as exc:
        print(f"CUDA test failed ({exc}); selecting CPU.")
        return "cpu"


def monitor_gpu(stop: threading.Event, path: Path) -> None:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["timestamp", "temperature_c", "gpu_util_percent", "memory_used_mib", "memory_total_mib"])
        while not stop.is_set():
            try:
                result = subprocess.run(
                    [exe, "--query-gpu=timestamp,temperature.gpu,utilization.gpu,memory.used,memory.total",
                     "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=5, check=True)
                row = next(csv.reader([result.stdout.strip()]))
                if len(row) == 5:
                    writer.writerow([v.strip() for v in row])
                    stream.flush()
            except Exception as exc:
                print(f"[telemetry] {exc}", flush=True)
                return
            stop.wait(10)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "training/windows/default_run.json")
    args = parser.parse_args()
    config_path = args.config if args.config.is_absolute() else (ROOT / args.config).resolve()
    if not config_path.is_file():
        print(f"Run config not found: {config_path}")
        return 2
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        import torch
    except Exception as exc:
        print(f"Startup failed: {exc}")
        print("Run TRAINER_SETUP.bat first, then check the JSON config.")
        return 2

    required_keys = ("dataset_root", "train_annotations", "validation_annotations", "provenance_csv")
    missing_keys = [key for key in required_keys if not config.get(key)]
    if missing_keys:
        print("Config is missing required fields: " + ", ".join(missing_keys))
        return 2
    paths = {key: resolve_path(str(config[key])) for key in required_keys}
    absent = [f"{key}: {path}" for key, path in paths.items() if not path.exists()]
    if absent:
        print("\nTRAINING NOT STARTED — dataset files are not ready:")
        for item in absent:
            print("  " + item)
        print("\nAdd a rights-reviewed COCO dataset and provenance CSV, then run TRAINER_START.bat again.")
        print("No fake or synthetic data will be passed off as real training data.")
        return 3
    if not paths["dataset_root"].is_dir():
        print(f"Dataset root is not a folder: {paths['dataset_root']}")
        return 2

    device = preflight(torch)
    epochs = int(config.get("epochs", 30))
    batch = int(config.get("batch_size", 1))
    image_size = int(config.get("image_size", 320))
    if epochs < 1 or batch < 1 or image_size < 64 or image_size % 32:
        print("Invalid config: epochs/batch_size must be positive and image_size >=64 and divisible by 32.")
        return 2

    checkpoint = resolve_path(str(config.get("checkpoint", "artifacts/prismformer.pt")))
    resume = bool(config.get("resume_if_checkpoint_exists", True) and checkpoint.is_file())
    run_id = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")
    run_dir = ROOT / "artifacts" / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    log_path = run_dir / "training.log"
    requested_threads = config.get("cpu_threads", "auto")
    cpu_threads = min(4, os.cpu_count() or 1) if str(requested_threads).lower() == "auto" else max(1, int(requested_threads))
    run_config = {
        **config, "run_id": run_id, "resolved_paths": {k: str(v) for k, v in paths.items()},
        "device_selected": device, "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda, "resume": resume,
        "started_local": datetime.now().astimezone().isoformat(),
        "process_priority": "BELOW_NORMAL", "cpu_threads_resolved": cpu_threads
    }
    (run_dir / "run_config.json").write_text(json.dumps(run_config, indent=2) + "\n", encoding="utf-8")
    command = [
        sys.executable, "-u", "-m", "training.prismformer.train",
        "--dataset-root", str(paths["dataset_root"]),
        "--train-annotations", str(paths["train_annotations"]),
        "--validation-annotations", str(paths["validation_annotations"]),
        "--provenance", str(paths["provenance_csv"]),
        "--epochs", str(epochs), "--batch-size", str(batch),
        "--image-size", str(image_size),
        "--learning-rate", str(config.get("learning_rate", 0.0003)),
        "--width", str(config.get("width", 0.5)),
        "--depth", str(config.get("depth", 0.5)),
        "--seed", str(config.get("seed", 2026)),
        "--device", device, "--output", str(checkpoint)
    ]
    max_train_images = config.get("max_train_images")
    max_validation_images = config.get("max_validation_images")
    if max_train_images is not None:
        command += ["--max-train-images", str(int(max_train_images))]
    if max_validation_images is not None:
        command += ["--max-validation-images", str(int(max_validation_images))]
    if resume:
        command.append("--resume")

    print(f"\nPrismFormer unattended run: {run_id}")
    print(f"Device: {device.upper()} | Priority: BELOW NORMAL | CPU threads: {cpu_threads}")
    print(f"Log: {log_path}")
    print(f"Checkpoint: {checkpoint}")
    print("Training uses the configured CPU-thread cap and available GPU resources at below-normal process priority. Keep the laptop plugged in and awake; closing the lid may suspend training.")
    print("Press Ctrl+C here to stop. The last completed epoch checkpoint is retained.\n")

    stop = threading.Event()
    monitor = None
    if device == "cuda":
        monitor = threading.Thread(target=monitor_gpu, args=(stop, run_dir / "gpu_telemetry.csv"), daemon=True)
        monitor.start()
    started = time.time()
    exit_code = 1
    env = {**os.environ, "PYTHONUNBUFFERED": "1",
           "OMP_NUM_THREADS": str(cpu_threads),
           "MKL_NUM_THREADS": str(cpu_threads)}
    # Below-normal priority keeps the Windows desktop responsive during training.
    flags = BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 0
    try:
        with log_path.open("w", encoding="utf-8", buffering=1) as log:
            log.write(json.dumps(run_config, indent=2) + "\n\n")
            process = subprocess.Popen(
                command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace", bufsize=1,
                env=env, creationflags=flags)
            assert process.stdout is not None
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
            exit_code = process.wait()
    except KeyboardInterrupt:
        print("\nStop requested; stopping after current process interruption.", flush=True)
        if "process" in locals() and process.poll() is None:
            process.terminate()
            try:
                exit_code = process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.kill()
                exit_code = process.wait()
        else:
            exit_code = 130
    except Exception as exc:
        print(f"Launcher error: {exc}")
        exit_code = 1
    finally:
        stop.set()
        if monitor is not None:
            monitor.join(timeout=6)
    elapsed = time.time() - started
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"\nExit code: {exit_code}\nElapsed seconds: {elapsed:.1f}\n")
    print(f"\nRun ended with exit code {exit_code}. Log: {log_path}")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
