"""Validate referential integrity and bounding boxes in COCO detection JSON."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ValidationReport:
    path: Path
    image_count: int = 0
    annotation_count: int = 0
    category_count: int = 0
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def _unique_ids(
    records: Any, section: str, report: ValidationReport
) -> dict[int, dict[str, Any]]:
    if not isinstance(records, list):
        report.errors.append(f"`{section}` must be a list")
        return {}

    indexed: dict[int, dict[str, Any]] = {}
    for position, record in enumerate(records):
        if not isinstance(record, dict):
            report.errors.append(f"{section}[{position}] must be an object")
            continue
        record_id = record.get("id")
        if not isinstance(record_id, int):
            report.errors.append(f"{section}[{position}].id must be an integer")
            continue
        if record_id in indexed:
            report.errors.append(f"duplicate {section} ID: {record_id}")
            continue
        indexed[record_id] = record
    return indexed


def validate_coco(path: Path) -> ValidationReport:
    report = ValidationReport(path=path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        report.errors.append(str(exc))
        return report

    if not isinstance(payload, dict):
        report.errors.append("COCO root must be a JSON object")
        return report

    images = _unique_ids(payload.get("images"), "images", report)
    annotations = _unique_ids(payload.get("annotations"), "annotations", report)
    categories = _unique_ids(payload.get("categories"), "categories", report)
    report.image_count = len(images)
    report.annotation_count = len(annotations)
    report.category_count = len(categories)

    file_names: set[str] = set()
    for image_id, image in images.items():
        file_name = image.get("file_name")
        width, height = image.get("width"), image.get("height")
        if not isinstance(file_name, str) or not file_name:
            report.errors.append(f"image {image_id}: invalid file_name")
        elif file_name in file_names:
            report.warnings.append(f"duplicate image file_name: {file_name}")
        else:
            file_names.add(file_name)
        if not isinstance(width, int) or width <= 0:
            report.errors.append(f"image {image_id}: width must be a positive integer")
        if not isinstance(height, int) or height <= 0:
            report.errors.append(f"image {image_id}: height must be a positive integer")

    category_names: set[str] = set()
    for category_id, category in categories.items():
        name = category.get("name")
        if not isinstance(name, str) or not name:
            report.errors.append(f"category {category_id}: invalid name")
        elif name in category_names:
            report.errors.append(f"duplicate category name: {name}")
        else:
            category_names.add(name)

    annotated_images: set[int] = set()
    for annotation_id, annotation in annotations.items():
        image_id = annotation.get("image_id")
        category_id = annotation.get("category_id")
        if image_id not in images:
            report.errors.append(
                f"annotation {annotation_id}: unknown image_id {image_id}"
            )
            continue
        if category_id not in categories:
            report.errors.append(
                f"annotation {annotation_id}: unknown category_id {category_id}"
            )
        annotated_images.add(image_id)

        bbox = annotation.get("bbox")
        if (
            not isinstance(bbox, list)
            or len(bbox) != 4
            or not all(isinstance(value, (int, float)) for value in bbox)
            or not all(math.isfinite(float(value)) for value in bbox)
        ):
            report.errors.append(f"annotation {annotation_id}: invalid bbox")
            continue
        x, y, width, height = map(float, bbox)
        if x < 0 or y < 0 or width <= 0 or height <= 0:
            report.errors.append(
                f"annotation {annotation_id}: bbox must have non-negative origin "
                "and positive size"
            )
            continue

        image = images[image_id]
        image_width = image.get("width")
        image_height = image.get("height")
        dimensions_are_valid = (
            isinstance(image_width, int)
            and image_width > 0
            and isinstance(image_height, int)
            and image_height > 0
        )
        if dimensions_are_valid and (
            x + width > image_width + 1e-3
            or y + height > image_height + 1e-3
        ):
            report.errors.append(
                f"annotation {annotation_id}: bbox exceeds image {image_id}"
            )

        area = annotation.get("area")
        expected_area = width * height
        if not isinstance(area, (int, float)) or area <= 0:
            report.errors.append(f"annotation {annotation_id}: invalid area")
        elif not math.isclose(float(area), expected_area, rel_tol=1e-3, abs_tol=1e-2):
            report.warnings.append(
                f"annotation {annotation_id}: area differs from bbox area"
            )

    negative_count = len(images) - len(annotated_images)
    if negative_count:
        report.warnings.append(
            f"{negative_count} image(s) contain no annotations; verify they are "
            "intentional negative samples"
        )
    if not categories:
        report.errors.append("no categories found")
    if not images:
        report.errors.append("no images found")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("json_files", nargs="+", type=Path)
    args = parser.parse_args()

    failed = False
    for path in args.json_files:
        report = validate_coco(path)
        status = "PASS" if report.ok else "FAIL"
        print(
            f"[{status}] {path}: images={report.image_count} "
            f"annotations={report.annotation_count} "
            f"categories={report.category_count}"
        )
        for warning in report.warnings:
            print(f"  WARN: {warning}")
        for error in report.errors:
            print(f"  ERROR: {error}")
        failed = failed or not report.ok
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
