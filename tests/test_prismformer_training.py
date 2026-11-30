from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
torch = pytest.importorskip("torch")
Image = pytest.importorskip("PIL.Image")

from prismformer.train import CocoPrismDataset, load_provenance


def _write_fixture(tmp_path: Path, approved: str):
    image_root = tmp_path
    (image_root / "images/train").mkdir(parents=True)
    Image.new("RGB", (32, 24), (40, 80, 120)).save(image_root / "images/train/sample.jpg")
    annotation = {
        "images": [{"id": 1, "file_name": "images/train/sample.jpg", "width": 32, "height": 24}],
        "categories": [{"id": 3, "name": "object"}],
        "annotations": [{"id": 1, "image_id": 1, "category_id": 3, "bbox": [4, 3, 12, 9]}],
    }
    annotation_path = tmp_path / "annotations.json"
    annotation_path.write_text(json.dumps(annotation), encoding="utf-8")
    manifest_path = tmp_path / "manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            "image_id", "local_path", "original_url", "license_url", "training_use_approved"
        ])
        writer.writeheader()
        writer.writerow({
            "image_id": "sample", "local_path": "images/train/sample.jpg",
            "original_url": "https://source.example/sample",
            "license_url": "https://license.example/terms",
            "training_use_approved": approved,
        })
    return annotation_path, manifest_path


def test_coco_dataset_requires_human_training_approval(tmp_path):
    annotation, manifest = _write_fixture(tmp_path, "no")
    with pytest.raises(ValueError, match="not human-approved"):
        CocoPrismDataset(annotation, tmp_path, load_provenance(manifest), 64,
                         require_training_approval=True)


def test_coco_dataset_loads_reviewed_image_and_normalized_box(tmp_path):
    annotation, manifest = _write_fixture(tmp_path, "yes")
    dataset = CocoPrismDataset(annotation, tmp_path, load_provenance(manifest), 64,
                               require_training_approval=True)
    image, target = dataset[0]
    assert image.shape == (3, 64, 64)
    assert image.dtype == torch.float32
    assert target.shape == (1, 5)
    assert target[0, 4].item() == 0
    assert torch.all(target[:, :4] >= 0)
    assert torch.all(target[:, :4] <= 1)



def test_validation_dataset_does_not_randomly_augment(tmp_path):
    annotation, manifest = _write_fixture(tmp_path, "no")
    dataset = CocoPrismDataset(annotation, tmp_path, load_provenance(manifest), 64,
                               require_training_approval=False, augment=False)
    _, first = dataset[0]
    _, second = dataset[0]
    assert torch.equal(first, second)


def test_coco_dataset_rejects_path_traversal(tmp_path):
    annotation, manifest = _write_fixture(tmp_path, "yes")
    data = json.loads(annotation.read_text(encoding="utf-8"))
    data["images"][0]["file_name"] = "../../outside.jpg"
    annotation.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="escapes dataset root"):
        CocoPrismDataset(annotation, tmp_path, load_provenance(manifest), 64,
                         require_training_approval=True)
