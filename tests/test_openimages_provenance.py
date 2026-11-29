import csv
from pathlib import Path
from tools.build_openimages_provenance import OUTPUT_FIELDS, build_manifest

def _write_info(path: Path, image_id: str, *, license_url: str) -> None:
    fields = ["ImageID", "OriginalURL", "OriginalLandingURL", "License", "Author", "Title", "OriginalSize", "OriginalMD5", "Rotation"]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
        writer.writerow({"ImageID": image_id, "OriginalURL": "https://images.example/a.jpg", "OriginalLandingURL": "https://example/item", "License": license_url, "Author": "A. Author", "Title": "A photo", "OriginalSize": "10", "OriginalMD5": "abc", "Rotation": "0"})

def test_provenance_join_preserves_source_fields_and_never_auto_approves(tmp_path):
    root = tmp_path / "dataset"
    (root / "images/train").mkdir(parents=True); (root / "images/validation").mkdir(parents=True)
    (root / "images/train/known-id.jpg").write_bytes(b"image")
    (root / "images/validation/unmatched.jpg").write_bytes(b"image")
    train_csv, val_csv = tmp_path / "train.csv", tmp_path / "val.csv"
    _write_info(train_csv, "known-id", license_url="https://creativecommons.org/licenses/by/2.0/")
    _write_info(val_csv, "other-id", license_url="https://example/license")
    output = root / "image_provenance.csv"
    counts = build_manifest(root, {"train": train_csv, "validation": val_csv}, output)
    assert counts == {"images": 2, "matched_metadata": 1, "missing_metadata": 1}
    with output.open(encoding="utf-8", newline="") as stream: rows = list(csv.DictReader(stream))
    assert list(rows[0]) == list(OUTPUT_FIELDS)
    matched = next(row for row in rows if row["image_id"] == "known-id")
    assert matched["original_landing_url"] == "https://example/item"
    assert matched["license_url"] == "https://creativecommons.org/licenses/by/2.0/"
    assert matched["author"] == "A. Author"
    assert matched["training_use_approved"] == matched["redistribution_approved"] == matched["commercial_use_approved"] == ""
    unmatched = next(row for row in rows if row["image_id"] == "unmatched")
    assert unmatched["license_url"] == ""

def test_provenance_builder_does_not_delete_adjacent_sqlite_file(tmp_path):
    root = tmp_path / "dataset"
    (root / "images/train").mkdir(parents=True)
    train_csv = tmp_path / "train.csv"
    _write_info(train_csv, "known-id", license_url="https://example/license")
    output = root / "image_provenance.csv"
    sidecar = output.with_suffix(output.suffix + ".sqlite3")
    sidecar.write_bytes(b"keep this unrelated user file")

    val_csv = tmp_path / "validation.csv"
    _write_info(val_csv, "different-id", license_url="https://example/license")
    build_manifest(root, {"train": train_csv, "validation": val_csv}, output)

    assert sidecar.read_bytes() == b"keep this unrelated user file"


def test_duplicate_source_image_ids_are_rejected(tmp_path):
    root = tmp_path / "dataset"
    (root / "images/train").mkdir(parents=True)
    train_csv = tmp_path / "train.csv"
    _write_info(train_csv, "duplicate-id", license_url="https://example/license")
    with train_csv.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["duplicate-id", "https://images.example/b.jpg", "https://example/other", "https://example/license", "B. Author", "Another photo", "10", "def", "0"])

    import pytest
    with pytest.raises(ValueError, match="duplicate Open Images ImageID"):
        build_manifest(root, {"train": train_csv, "validation": train_csv}, root / "manifest.csv")


def test_duplicate_local_image_ids_are_rejected(tmp_path):
    root = tmp_path / "dataset"
    train_dir = root / "images/train"
    train_dir.mkdir(parents=True)
    (train_dir / "same-id.jpg").write_bytes(b"one")
    (train_dir / "same-id.png").write_bytes(b"two")
    train_csv, val_csv = tmp_path / "train.csv", tmp_path / "val.csv"
    _write_info(train_csv, "same-id", license_url="https://example/license")
    _write_info(val_csv, "other-id", license_url="https://example/license")

    import pytest
    with pytest.raises(ValueError, match="duplicate local image ID"):
        build_manifest(root, {"train": train_csv, "validation": val_csv}, root / "manifest.csv")


def test_failed_manifest_build_preserves_previous_output_atomically(tmp_path):
    root = tmp_path / "dataset"
    train_dir = root / "images/train"
    train_dir.mkdir(parents=True)
    (train_dir / "a-valid.jpg").write_bytes(b"first")
    (train_dir / "same-id.jpg").write_bytes(b"second")
    (train_dir / "same-id.png").write_bytes(b"third")
    train_csv, val_csv = tmp_path / "train.csv", tmp_path / "val.csv"
    _write_info(train_csv, "a-valid", license_url="https://example/license")
    _write_info(val_csv, "other-id", license_url="https://example/license")
    output = root / "image_provenance.csv"
    output.write_text("previous manifest must survive\\n", encoding="utf-8")

    import pytest
    with pytest.raises(ValueError, match="duplicate local image ID"):
        build_manifest(root, {"train": train_csv, "validation": val_csv}, output)

    assert output.read_text(encoding="utf-8") == "previous manifest must survive\\n"
    assert list(root.glob(".image_provenance.csv.*.tmp")) == []


def test_duplicate_metadata_csv_headers_are_rejected(tmp_path):
    csv_path = tmp_path / "bad.csv"
    csv_path.write_text(
        "ImageID,ImageID,OriginalURL,OriginalLandingURL,License,Author,Title,OriginalSize,OriginalMD5,Rotation\\n",
        encoding="utf-8",
    )
    root = tmp_path / "dataset"
    (root / "images/train").mkdir(parents=True)
    import pytest
    with pytest.raises(ValueError, match="duplicate CSV column names"):
        build_manifest(root, {"train": csv_path, "validation": csv_path}, root / "manifest.csv")


def test_require_metadata_rejects_unmatched_images_without_replacing_manifest(tmp_path):
    root = tmp_path / "dataset"
    (root / "images/train").mkdir(parents=True)
    (root / "images/train/unmatched.jpg").write_bytes(b"image")
    train_csv, val_csv = tmp_path / "train.csv", tmp_path / "val.csv"
    _write_info(train_csv, "some-other-id", license_url="https://example/license")
    _write_info(val_csv, "another-id", license_url="https://example/license")
    output = root / "image_provenance.csv"
    output.write_text("known-good-manifest\\n", encoding="utf-8")

    import pytest
    with pytest.raises(ValueError, match="missing Open Images metadata"):
        build_manifest(root, {"train": train_csv, "validation": val_csv}, output, require_metadata=True)

    assert output.read_text(encoding="utf-8") == "known-good-manifest\\n"
    assert list(root.glob(".image_provenance.csv.*.tmp")) == []


def test_unsupported_split_names_are_rejected_before_writing(tmp_path):
    root = tmp_path / "dataset"
    output = root / "image_provenance.csv"

    import pytest
    with pytest.raises(ValueError, match="unsupported dataset splits"):
        build_manifest(root, {"test": tmp_path / "test.csv"}, output)

    assert not output.exists()
