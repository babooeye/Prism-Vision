"""Guided Windows launcher with preflight checks, run configs, and durable logs."""
from __future__ import annotations
import csv, json, os, shutil, subprocess, sys, threading, time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

def ask(label: str, default: str | None = None) -> str:
    value = input(f"{label} [{default}]: " if default is not None else f"{label}: ").strip()
    return value or (default or "")

def ask_int(label: str, default: int, minimum: int, multiple: int | None = None) -> int:
    while True:
        try:
            value = int(ask(label, str(default)))
            if value < minimum or (multiple and value % multiple): raise ValueError
            return value
        except ValueError:
            print(f"Enter a whole number >= {minimum}" + (f" and divisible by {multiple}." if multiple else "."))

def ask_float(label: str, default: float, minimum: float) -> float:
    while True:
        try:
            value = float(ask(label, str(default)))
            if value < minimum: raise ValueError
            return value
        except ValueError: print(f"Enter a number >= {minimum}.")

def resolve_path(raw: str) -> Path:
    path = Path(raw).expanduser()
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()

def device_preflight(torch) -> str:
    print("\n--- Hardware preflight ---")
    print(f"Python: {sys.version.split()[0]} | PyTorch: {torch.__version__} | CUDA build: {torch.version.cuda or 'CPU-only'}")
    if not torch.cuda.is_available():
        print("CUDA unavailable; this run will use CPU.")
        return "cpu"
    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {torch.cuda.get_device_name(0)} | Compute capability: {props.major}.{props.minor} | VRAM: {props.total_memory / 1024**3:.2f} GiB")
    try:
        probe = torch.randn((1, 3, 64, 64), device="cuda")
        _ = (probe * probe).mean().item()
        del probe
        torch.cuda.synchronize()
        print("CUDA allocation/kernel smoke test: PASS")
        return "cuda"
    except Exception as exc:
        print(f"CUDA smoke test failed: {exc}\nFalling back to CPU.")
        return "cpu"

def gpu_monitor(stop_event: threading.Event, telemetry_path: Path) -> None:
    """Sample NVIDIA telemetry without making nvidia-smi a hard dependency."""
    executable = shutil.which("nvidia-smi")
    if not executable:
        print("[GPU] nvidia-smi not found; temperature/utilization telemetry unavailable.")
        return
    with telemetry_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["timestamp", "temperature_c", "gpu_util_percent", "memory_used_mib", "memory_total_mib"])
        while not stop_event.is_set():
            try:
                result = subprocess.run(
                    [executable, "--query-gpu=timestamp,temperature.gpu,utilization.gpu,memory.used,memory.total",
                     "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=5, check=True
                )
                row = next(csv.reader([result.stdout.strip()]))
                if len(row) == 5:
                    writer.writerow([value.strip() for value in row])
                    stream.flush()
                    print(f"[GPU] {row[1].strip()} C | {row[2].strip()}% load | {row[3].strip()}/{row[4].strip()} MiB VRAM")
            except Exception as exc:
                print(f"[GPU] telemetry sample failed: {exc}")
            stop_event.wait(10)


def main() -> int:
    print("\nPrism Vision | PrismFormer Developer Trainer")
    print("Hardware preflight, reproducible settings, live console metrics, and durable logs.")
    print("No dataset downloads or training start without your input.\n")
    try: import torch
    except ImportError:
        print("PyTorch is missing. Run TRAINER_SETUP.bat first.")
        return 2
    device = device_preflight(torch)
    dataset = resolve_path(ask("Dataset root folder"))
    train_json = resolve_path(ask("Training COCO annotations JSON"))
    val_json = resolve_path(ask("Validation COCO annotations JSON"))
    provenance = resolve_path(ask("Reviewed provenance CSV"))
    missing = [p for p in (dataset, train_json, val_json, provenance) if not p.exists()]
    if missing:
        print("Missing paths:")
        for path in missing: print(f"  - {path}")
        print("Nothing was started.")
        return 2
    if not dataset.is_dir():
        print("Dataset root must be a folder. Nothing was started.")
        return 2
    print("\n--- Run settings ---")
    epochs = ask_int("Epochs", 50, 1)
    batch = ask_int("Batch size (start at 1 on GTX 960M)", 1, 1)
    size = ask_int("Image size", 320, 64, 32)
    lr = ask_float("Learning rate", 0.0003, 0.0000001)
    width = ask_float("Model width multiplier", 0.5, 0.125)
    depth = ask_float("Model depth multiplier", 0.5, 0.125)
    seed = ask_int("Random seed", 2026, 0)
    output = resolve_path(ask("Checkpoint file", "artifacts/prismformer.pt"))
    resume = ask("Resume from this checkpoint? (y/N)", "N").lower() in {"y", "yes"}
    if resume and not output.is_file():
        print(f"Checkpoint not found: {output}")
        return 2
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = ROOT / "artifacts" / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    log_path, config_path = run_dir / "training.log", run_dir / "run_config.json"
    config = {
        "run_id": run_id, "created_local": datetime.now().astimezone().isoformat(),
        "device": device, "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(0) if device == "cuda" else None,
        "dataset_root": str(dataset), "train_annotations": str(train_json),
        "validation_annotations": str(val_json), "provenance_csv": str(provenance),
        "epochs": epochs, "batch_size": batch, "image_size": size, "learning_rate": lr,
        "width": width, "depth": depth, "seed": seed, "checkpoint": str(output), "resume": resume
    }
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    command = [
        sys.executable, "-u", "-m", "training.prismformer.train",
        "--dataset-root", str(dataset), "--train-annotations", str(train_json),
        "--validation-annotations", str(val_json), "--provenance", str(provenance),
        "--epochs", str(epochs), "--batch-size", str(batch), "--image-size", str(size),
        "--learning-rate", str(lr), "--width", str(width), "--depth", str(depth),
        "--seed", str(seed), "--device", device, "--output", str(output)
    ]
    if resume: command.append("--resume")
    print(f"\nRun ID: {run_id}\nDevice: {device.upper()}\nLog: {log_path}\nConfig: {config_path}\nCheckpoint: {output}")
    print("Epoch metrics stream to this window and training.log. Ctrl+C stops the run.\n")
    started, exit_code = time.time(), 1
    stop_monitor = threading.Event()
    monitor = None
    if device == "cuda":
        telemetry_path = run_dir / "gpu_telemetry.csv"
        monitor = threading.Thread(target=gpu_monitor, args=(stop_monitor, telemetry_path), daemon=True)
        monitor.start()
        print(f"GPU telemetry CSV: {telemetry_path}")
    try:
        with log_path.open("w", encoding="utf-8", buffering=1) as log:
            log.write(json.dumps(config, indent=2) + "\n\n")
            process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                bufsize=1, env={**os.environ, "PYTHONUNBUFFERED": "1"})
            assert process.stdout is not None
            for line in process.stdout:
                print(line, end="")
                log.write(line)
            exit_code = process.wait()
    except KeyboardInterrupt:
        print("\nStop requested; terminating trainer.")
        if "process" in locals() and process.poll() is None:
            process.terminate()
            exit_code = process.wait()
        else: exit_code = 130
    except Exception as exc:
        print(f"Launcher error: {exc}")
        exit_code = 1
    stop_monitor.set()
    if monitor is not None:
        monitor.join(timeout=6)
    elapsed = time.time() - started
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"\nLauncher exit code: {exit_code}\nElapsed seconds: {elapsed:.1f}\n")
    print(f"\nExit code: {exit_code} | elapsed: {elapsed / 60:.1f} minutes")
    print(f"Log: {log_path}\nConfig: {config_path}")
    print(f"Checkpoint: {output}" if exit_code == 0 else "Review the log; last completed epoch checkpoint is retained.")
    return exit_code

if __name__ == "__main__":
    raise SystemExit(main())
