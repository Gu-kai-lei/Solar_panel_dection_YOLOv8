import json
from pathlib import Path

from scripts.validate_coco import validate_coco


def write_payload(path: Path, *, category_id: int = 1) -> None:
    payload = {
        "images": [
            {"id": 1, "file_name": "panel.jpg", "width": 100, "height": 80}
        ],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": category_id,
                "bbox": [10, 10, 20, 30],
                "area": 600,
                "iscrowd": 0,
            }
        ],
        "categories": [{"id": 1, "name": "solar-panel"}],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_valid_coco_passes(tmp_path: Path) -> None:
    path = tmp_path / "valid.json"
    write_payload(path)
    report = validate_coco(path)
    assert report.ok
    assert report.image_count == 1
    assert report.annotation_count == 1


def test_unknown_category_fails(tmp_path: Path) -> None:
    path = tmp_path / "invalid.json"
    write_payload(path, category_id=2)
    report = validate_coco(path)
    assert not report.ok
    assert any("unknown category_id" in error for error in report.errors)


def test_invalid_dimensions_are_reported_without_crashing(tmp_path: Path) -> None:
    path = tmp_path / "invalid_dimensions.json"
    write_payload(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["images"][0]["width"] = None
    path.write_text(json.dumps(payload), encoding="utf-8")

    report = validate_coco(path)
    assert not report.ok
    assert any("width must be" in error for error in report.errors)
