#!/usr/bin/env python3
"""Join official Open Images image-information CSVs to exported local images.

This records source metadata; it does not determine whether an image is legally
cleared for training. Human review fields are deliberately left blank.
"""
from __future__ import annotations
import argparse, csv, json, sqlite3
from datetime import datetime, timezone
from pathlib import Path
import tempfile
from typing import Iterable

FIELDS = ("ImageID", "OriginalURL", "OriginalLandingURL", "License", "Author", "Title", "OriginalSize", "OriginalMD5", "Rotation")
OUTPUT_FIELDS = ("source_dataset", "image_id", "local_path", "original_url", "original_landing_url", "license_url", "author", "title", "obtained_utc", "annotation_source", "annotation_license", "training_use_approved", "redistribution_approved", "commercial_use_approved", "reviewed_by", "review_date", "notes")

def _iter_image_info(path: Path) -> Iterable[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        headers = reader.fieldnames or []
        if len(headers) != len(set(headers)):
            raise ValueError(f"{path}: duplicate CSV column names")
        missing = set(FIELDS) - set(headers)
        if missing:
            raise ValueError(f"{path}: missing required columns: {', '.join(sorted(missing))}")
        for row in reader:
            image_id = (row.get("ImageID") or "").strip()
            if image_id:
                yield {field: (row.get(field) or "").strip() for field in FIELDS}

def build_manifest(dataset_root: Path, split_csvs: dict[str, Path], output: Path, *, require_metadata: bool = False) -> dict[str, int]:
    unsupported_splits = set(split_csvs) - {"train", "validation"}
    if unsupported_splits:
        raise ValueError(f"unsupported dataset splits: {', '.join(sorted(unsupported_splits))}; expected train and/or validation")
    output.parent.mkdir(parents=True, exist_ok=True)
    # Keep the scratch index isolated: never delete a user file next to the manifest.
    with tempfile.NamedTemporaryFile(prefix="prismvision-openimages-", suffix=".sqlite3") as temp_db:
        db_path = Path(temp_db.name)
    db = sqlite3.connect(db_path)
    try:
        db.execute("CREATE TABLE image_info (image_id TEXT PRIMARY KEY, split TEXT NOT NULL, payload TEXT NOT NULL)")
        for split, csv_path in split_csvs.items():
            for row in _iter_image_info(csv_path):
                try:
                    db.execute("INSERT INTO image_info(image_id, split, payload) VALUES (?, ?, ?)", (row["ImageID"], split, json.dumps(row, ensure_ascii=False)))
                except sqlite3.IntegrityError as exc:
                    previous = db.execute("SELECT split FROM image_info WHERE image_id=?", (row["ImageID"],)).fetchone()
                    previous_split = previous[0] if previous else "unknown"
                    raise ValueError(f"duplicate Open Images ImageID {row['ImageID']!r} in {split!r}; first seen in {previous_split!r}") from exc
        db.commit()
        obtained = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
        counts = {"images": 0, "matched_metadata": 0, "missing_metadata": 0}
        seen_local_ids: dict[str, str] = {}
        # Build beside the destination and atomically replace it only after a full
        # successful write. A validation error must not destroy a previous manifest.
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", prefix=f".{output.name}.",
            suffix=".tmp", dir=output.parent, delete=False,
        ) as temp_output_stream:
            temp_output = Path(temp_output_stream.name)
            try:
                writer = csv.DictWriter(temp_output_stream, fieldnames=OUTPUT_FIELDS)
                writer.writeheader()
                for split in ("train", "validation"):
                    image_dir = dataset_root / "images" / split
                    if not image_dir.is_dir():
                        continue
                    for image_path in sorted(p for p in image_dir.iterdir() if p.is_file()):
                        image_id = image_path.stem
                        previous_path = seen_local_ids.get(image_id)
                        if previous_path is not None:
                            raise ValueError(f"duplicate local image ID {image_id!r}: {previous_path} and {image_path}")
                        seen_local_ids[image_id] = image_path.relative_to(dataset_root).as_posix()
                        found = db.execute("SELECT payload FROM image_info WHERE image_id=? AND split=?", (image_id, split)).fetchone()
                        if require_metadata and not found:
                            raise ValueError(f"missing Open Images metadata for {split} image {image_id!r}; refusing to write a training manifest")
                        metadata = json.loads(found[0]) if found else {}
                        counts["images"] += 1
                        counts["matched_metadata" if found else "missing_metadata"] += 1
                        writer.writerow({
                            "source_dataset": "Open Images V7", "image_id": image_id,
                            "local_path": image_path.relative_to(dataset_root).as_posix(),
                            "original_url": metadata.get("OriginalURL", ""),
                            "original_landing_url": metadata.get("OriginalLandingURL", ""),
                            "license_url": metadata.get("License", ""),
                            "author": metadata.get("Author", ""), "title": metadata.get("Title", ""),
                            "obtained_utc": obtained, "annotation_source": "Open Images V7",
                            "annotation_license": "https://creativecommons.org/licenses/by/4.0/",
                            "training_use_approved": "", "redistribution_approved": "",
                            "commercial_use_approved": "", "reviewed_by": "", "review_date": "",
                            "notes": "Source metadata joined; individual rights review required before training.",
                        })
                temp_output_stream.flush()
                temp_output_stream.close()
                temp_output.replace(output)
            finally:
                temp_output.unlink(missing_ok=True)
        return counts
    finally:
        db.close()
        db_path.unlink(missing_ok=True)

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--train-image-info", type=Path, required=True)
    parser.add_argument("--validation-image-info", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--require-metadata", action="store_true", help="fail instead of recording images with missing source metadata")
    args = parser.parse_args()
    output = args.output or args.dataset / "image_provenance.csv"
    counts = build_manifest(args.dataset, {"train": args.train_image_info, "validation": args.validation_image_info}, output, require_metadata=args.require_metadata)
    print(json.dumps({"output": str(output), **counts}, indent=2))
    if counts["missing_metadata"]:
        print("WARNING: some images lack matching image-information rows; do not treat them as rights-cleared.")

if __name__ == "__main__": main()
