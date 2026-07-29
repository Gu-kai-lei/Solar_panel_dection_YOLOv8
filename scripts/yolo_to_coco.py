"""Convert a Roboflow/Ultralytics YOLO detection dataset to COCO JSON.

Expected layout::

    dataset/
      data.yaml
      train/images, train/labels
      valid/images, valid/labels
      test/images, test/labels

COCO category IDs start at 1, while YOLO class IDs start at 0.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from PIL import Image


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class SplitStats:
    images: int = 0
    annotations: int = 0
    negative_images: int = 0
    missing_label_files: int = 0
    skipped_lines: int = 0


def read_names(data_yaml: Path) -> list[str]:
    """Read class names from either list-style or dict-style data.yaml."""
    if not data_yaml.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {data_yaml}")

    payload = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or "names" not in payload:
        raise ValueError(f"`names` is missing from {data_yaml}")

    names = payload["names"]
    if isinstance(names, list):
        parsed = [str(name).strip() for name in names]
    elif isinstance(names, dict):
        try:
            indexed = sorted((int(key), str(value).strip()) for key, value in names.items())
        except (TypeError, ValueError) as exc:
            raise ValueError("Class-name dictionary keys must be integer-like") from exc
        expected = list(range(len(indexed)))
        actual = [index for index, _ in indexed]
        if actual != expected:
            raise ValueError(
                f"Class IDs must be contiguous from 0; found {actual}, expected {expected}"
            )
        parsed = [name for _, name in indexed]
    else:
        raise ValueError("`names` must be a list or an integer-keyed dictionary")

    if not parsed or any(not name for name in parsed):
        raise ValueError("At least one non-empty class name is required")
    return parsed


def _parse_label_line(
    raw: str,
    *,
    path: Path,
    line_number: int,
    class_count: int,
) -> tuple[int, float, float, float, float]:
    parts = raw.split()
    if len(parts) != 5:
        raise ValueError(
            f"{path}:{line_number}: expected 5 fields, found {len(parts)}"
        )

    try:
        class_value = float(parts[0])
        coords = tuple(float(value) for value in parts[1:])
    except ValueError as exc:
        raise ValueError(f"{path}:{line_number}: non-numeric label value") from exc

    if not class_value.is_integer():
        raise ValueError(f"{path}:{line_number}: class ID must be an integer")
    class_id = int(class_value)
    if not 0 <= class_id < class_count:
        raise ValueError(
            f"{path}:{line_number}: class ID {class_id} is outside "
            f"[0, {class_count - 1}]"
        )

    if not all(math.isfinite(value) for value in coords):
        raise ValueError(f"{path}:{line_number}: coordinates must be finite")
    xc, yc, bw, bh = coords
    if bw <= 0 or bh <= 0:
        raise ValueError(f"{path}:{line_number}: width and height must be positive")
    if not all(0.0 <= value <= 1.0 for value in coords):
        raise ValueError(
            f"{path}:{line_number}: normalized coordinates must be within [0, 1]"
        )
    return class_id, xc, yc, bw, bh


def convert_split(
    root: Path,
    split: str,
    names: list[str],
    *,
    strict: bool = False,
) -> tuple[dict[str, Any], SplitStats, list[str]]:
    """Convert one split and return COCO data, statistics, and warnings."""
    img_dir = root / split / "images"
    label_dir = root / split / "labels"
    if not img_dir.is_dir():
        raise FileNotFoundError(f"Image directory not found: {img_dir}")
    if not label_dir.is_dir():
        raise FileNotFoundError(f"Label directory not found: {label_dir}")

    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    warnings: list[str] = []
    stats = SplitStats()
    ann_id = 1

    image_paths = sorted(
        path for path in img_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not image_paths:
        raise ValueError(f"No supported images found in {img_dir}")

    for img_id, img_path in enumerate(image_paths, start=1):
        with Image.open(img_path) as image:
            width, height = image.size
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid image dimensions for {img_path}")

        images.append(
            {
                "id": img_id,
                "file_name": img_path.name,
                "width": width,
                "height": height,
            }
        )
        stats.images += 1

        label_path = label_dir / f"{img_path.stem}.txt"
        if not label_path.exists():
            stats.negative_images += 1
            stats.missing_label_files += 1
            warnings.append(f"{label_path}: missing label file; treated as negative image")
            continue

        valid_for_image = 0
        for line_number, raw in enumerate(
            label_path.read_text(encoding="utf-8-sig").splitlines(), start=1
        ):
            raw = raw.strip()
            if not raw:
                continue
            try:
                class_id, xc, yc, bw, bh = _parse_label_line(
                    raw,
                    path=label_path,
                    line_number=line_number,
                    class_count=len(names),
                )
            except ValueError as exc:
                if strict:
                    raise
                stats.skipped_lines += 1
                warnings.append(str(exc))
                continue

            x1 = max(0.0, (xc - bw / 2) * width)
            y1 = max(0.0, (yc - bh / 2) * height)
            x2 = min(float(width), (xc + bw / 2) * width)
            y2 = min(float(height), (yc + bh / 2) * height)
            box_width = x2 - x1
            box_height = y2 - y1
            if box_width <= 0 or box_height <= 0:
                message = f"{label_path}:{line_number}: empty box after clipping"
                if strict:
                    raise ValueError(message)
                stats.skipped_lines += 1
                warnings.append(message)
                continue

            annotations.append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": class_id + 1,
                    "bbox": [
                        round(x1, 3),
                        round(y1, 3),
                        round(box_width, 3),
                        round(box_height, 3),
                    ],
                    "area": round(box_width * box_height, 3),
                    "iscrowd": 0,
                }
            )
            ann_id += 1
            valid_for_image += 1
            stats.annotations += 1

        if valid_for_image == 0:
            stats.negative_images += 1

    data = {
        "info": {
            "description": "Converted from YOLO detection annotations",
            "source_split": split,
        },
        "images": images,
        "annotations": annotations,
        "categories": [
            {"id": index + 1, "name": name}
            for index, name in enumerate(names)
        ],
    }
    return data, stats, warnings


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert YOLO detection labels to COCO JSON"
    )
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out-dir", default="annotations", type=Path)
    parser.add_argument(
        "--splits",
        nargs="+",
        default=("train", "valid", "test"),
        help="Dataset split directory names to convert",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Stop at the first malformed or out-of-range label",
    )
    args = parser.parse_args()

    root = args.root.resolve()
    names = read_names(root / "data.yaml")
    out_dir = args.out_dir if args.out_dir.is_absolute() else root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    for split in args.splits:
        data, stats, warnings = convert_split(
            root, split, names, strict=args.strict
        )
        out_file = out_dir / f"{split}_coco.json"
        out_file.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(
            f"{split}: images={stats.images} "
            f"annotations={stats.annotations} "
            f"negative_images={stats.negative_images} "
            f"skipped_lines={stats.skipped_lines} -> {out_file}"
        )
        for warning in warnings:
            print(f"[WARN] {warning}")


if __name__ == "__main__":
    main()
