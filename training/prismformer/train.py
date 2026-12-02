"""Deterministic COCO-format trainer for PrismFormer.

Images are stretched to a square, matching the first native inference shell.
Every training image must have a human-reviewed provenance manifest row with
training_use_approved=yes and non-empty source URL/license fields.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset

from .loss import prismformer_loss
from .metrics import evaluate_map50
from .model import PrismFormer, PrismFormerConfig


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def load_provenance(path: Path) -> dict[str, dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    required = {"image_id", "local_path", "original_url", "license_url", "training_use_approved"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"provenance manifest must contain columns: {', '.join(sorted(required))}")
    result: dict[str, dict[str, str]] = {}
    for row in rows:
        image_id = row["image_id"].strip()
        if not image_id or image_id in result:
            raise ValueError(f"blank or duplicate provenance image ID: {image_id!r}")
        result[image_id] = row
    return result


class CocoPrismDataset(Dataset):
    def __init__(self, annotation_file: Path, image_root: Path, provenance: dict[str, dict[str, str]],
                 image_size: int, *, require_training_approval: bool, augment: bool = False,
                 max_images: int | None = None):
        data = json.loads(annotation_file.read_text(encoding="utf-8"))
        categories = sorted(data.get("categories", []), key=lambda item: item["id"])
        category_ids = [int(item["id"]) for item in categories]
        if len(set(category_ids)) != len(category_ids):
            raise ValueError(f"{annotation_file}: duplicate category IDs")
        self.category_to_index = {category_id: index for index, category_id in enumerate(category_ids)}
        self.class_names = [str(item["name"]).strip() for item in categories]
        if len(set(self.class_names)) != len(self.class_names) or any(not name for name in self.class_names):
            raise ValueError("COCO category names must be non-empty and unique")
        if not self.category_to_index:
            raise ValueError(f"{annotation_file}: no categories defined")
        if max_images is not None and max_images < 1:
            raise ValueError("max_images must be positive when specified")
        self.image_size = image_size
        self.augment = augment
        image_rows = data.get("images", [])
        image_ids = [int(item["id"]) for item in image_rows]
        if len(set(image_ids)) != len(image_ids):
            raise ValueError(f"{annotation_file}: duplicate image IDs")
        images = {int(item["id"]): item for item in image_rows}
        annotations: dict[int, list[list[float]]] = {image_id: [] for image_id in images}
        for ann in data.get("annotations", []):
            if ann.get("iscrowd", 0):
                continue
            image_id = int(ann["image_id"])
            if image_id not in images:
                raise ValueError(f"annotation references missing image ID {image_id}")
            category_id = int(ann["category_id"])
            if category_id not in self.category_to_index:
                raise ValueError(f"annotation references unknown category ID {category_id}")
            x, y, width, height = map(float, ann["bbox"])
            info = images[image_id]
            iw, ih = float(info["width"]), float(info["height"])
            if not np.isfinite([x, y, width, height, iw, ih]).all() or iw <= 0 or ih <= 0:
                raise ValueError(f"invalid image dimensions or annotation box for image ID {image_id}")
            x1, y1 = max(0.0, x), max(0.0, y)
            x2, y2 = min(iw, x + width), min(ih, y + height)
            if x2 <= x1 or y2 <= y1:
                continue
            cx, cy = (x1 + x2) / (2 * iw), (y1 + y2) / (2 * ih)
            nw, nh = (x2 - x1) / iw, (y2 - y1) / ih
            annotations[image_id].append([cx, cy, nw, nh, float(self.category_to_index[category_id])])

        self.samples = []
        for image_id, info in images.items():
            filename = Path(info["file_name"]).name
            relative_path = Path(info["file_name"]).as_posix()
            root_resolved = image_root.resolve()
            image_path = (image_root / info["file_name"]).resolve()
            if not image_path.is_relative_to(root_resolved):
                raise ValueError(f"COCO image path escapes dataset root: {info['file_name']!r}")
            row = provenance.get(Path(filename).stem)
            if row is None:
                raise ValueError(f"image {filename!r} has no provenance row")
            if Path(row.get("local_path", "")).as_posix() != relative_path:
                raise ValueError(f"provenance path mismatch for image {filename!r}")
            if not row.get("original_url", "").strip() or not row.get("license_url", "").strip():
                raise ValueError(f"image {filename!r} has incomplete source metadata")
            approved = row.get("training_use_approved", "").strip().lower() in {"yes", "true", "1"}
            if require_training_approval and not approved:
                if max_images is None:
                    raise ValueError(f"image {filename!r} is not human-approved for training")
                # Benchmark mode may sample only explicitly approved images. It never
                # changes approval metadata or includes unapproved images in training.
                continue
            if not image_path.is_file():
                raise ValueError(f"image file is missing: {image_path}")
            self.samples.append((image_path, annotations[image_id]))
            if max_images is not None and len(self.samples) >= max_images:
                break
        if not self.samples:
            raise ValueError(f"{annotation_file}: no usable images")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, boxes = self.samples[index]
        with Image.open(path) as source:
            image = source.convert("RGB").resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
            array = np.asarray(image, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(array).permute(2, 0, 1).contiguous()
        target = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 5)
        if self.augment and random.random() < 0.5:
            tensor = tensor.flip(-1)
            if target.numel():
                target[:, 0] = 1.0 - target[:, 0]
        return tensor, target


def collate_batch(batch):
    images, targets = zip(*batch)
    return torch.stack(images), list(targets)


def save_checkpoint(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent, delete=False)
    temp_path = Path(handle.name)
    handle.close()
    try:
        torch.save(payload, temp_path)
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--train-annotations", type=Path, required=True)
    parser.add_argument("--validation-annotations", type=Path, required=True)
    parser.add_argument("--provenance", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/prismformer.pt"))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--width", type=float, default=0.5)
    parser.add_argument("--depth", type=float, default=0.5)
    parser.add_argument("--learning-rate", type=float, default=0.0003)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto",
                        help="Training device; the Windows launcher passes its verified preflight choice.")
    parser.add_argument("--max-train-images", type=int, default=None,
                        help="Optional cap; when set, benchmark mode uses only explicitly approved training images.")
    parser.add_argument("--max-validation-images", type=int, default=None,
                        help="Optional validation image cap for short benchmark runs.")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.image_size < 64 or args.image_size % 32:
        parser.error("epochs/batch-size must be positive; image-size must be >=64 and divisible by 32")
    if args.max_train_images is not None and args.max_train_images < 1:
        parser.error("--max-train-images must be positive")
    if args.max_validation_images is not None and args.max_validation_images < 1:
        parser.error("--max-validation-images must be positive")

    seed_everything(args.seed)
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda was requested, but PyTorch cannot access CUDA")
    selected_device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(selected_device)
    provenance = load_provenance(args.provenance)
    train_set = CocoPrismDataset(args.train_annotations, args.dataset_root, provenance,
                                 args.image_size, require_training_approval=True, augment=True,
                                 max_images=args.max_train_images)
    val_set = CocoPrismDataset(args.validation_annotations, args.dataset_root, provenance,
                               args.image_size, require_training_approval=False, augment=False,
                               max_images=args.max_validation_images)
    print(f"Dataset samples selected: train={len(train_set)} validation={len(val_set)} classes={len(train_set.class_names)}",
          flush=True)
    if train_set.category_to_index != val_set.category_to_index or train_set.class_names != val_set.class_names:
        raise ValueError("training and validation category mappings or names differ")
    train_paths = {path for path, _ in train_set.samples}
    validation_paths = {path for path, _ in val_set.samples}
    overlap = train_paths & validation_paths
    if overlap:
        raise ValueError(f"training and validation image leakage detected: {next(iter(overlap))}")
    classes = len(train_set.category_to_index)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              num_workers=0, collate_fn=collate_batch)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False,
                            num_workers=0, collate_fn=collate_batch)
    model_config = PrismFormerConfig(classes, args.width, args.depth)
    model = PrismFormer(model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.0005)
    start_epoch = 0
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))
    if args.resume:
        checkpoint = torch.load(args.output, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if "scheduler_state_dict" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        start_epoch = int(checkpoint["epoch"]) + 1

    for epoch in range(start_epoch, args.epochs):
        model.train()
        train_total = 0.0
        for images, targets in train_loader:
            images = images.to(device)
            targets = [target.to(device) for target in targets]
            optimizer.zero_grad(set_to_none=True)
            predictions = model(images)
            losses = prismformer_loss(predictions, targets, classes, image_size=args.image_size)
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            optimizer.step()
            train_total += float(losses["total"].detach())
        scheduler.step()

        model.eval()
        val_total = 0.0
        with torch.no_grad():
            for images, targets in val_loader:
                images = images.to(device)
                targets = [target.to(device) for target in targets]
                val_total += float(prismformer_loss(model(images), targets, classes,
                                                     image_size=args.image_size)["total"])
        train_average = train_total / max(1, len(train_loader))
        val_average = val_total / max(1, len(val_loader))
        metrics = evaluate_map50(model, val_loader, classes, device, image_size=args.image_size)
        print(f"epoch={epoch + 1}/{args.epochs} train_loss={train_average:.5f} val_loss={val_average:.5f} val_mAP50={metrics['map50']:.5f} device={device}", flush=True)
        save_checkpoint(args.output, {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "config": {"num_classes": classes, "width": args.width, "depth": args.depth,
                       "image_size": args.image_size, "seed": args.seed},
            "category_to_index": train_set.category_to_index,
            "class_names": train_set.class_names,
            "train_loss": train_average,
            "validation_loss": val_average,
            "validation_map50": metrics["map50"],
            "validation_per_class_ap50": metrics["per_class_ap50"],
        })


if __name__ == "__main__":
    main()
