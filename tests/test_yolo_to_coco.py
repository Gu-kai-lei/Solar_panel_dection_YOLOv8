from pathlib import Path

import pytest
from PIL import Image

from scripts.yolo_to_coco import convert_split, read_names


def make_split(root: Path, split: str = "train") -> None:
    image_dir = root / split / "images"
    label_dir = root / split / "labels"
    image_dir.mkdir(parents=True)
    label_dir.mkdir(parents=True)
    Image.new("RGB", (100, 80), color="white").save(image_dir / "panel.jpg")


def test_reads_list_and_dict_names(tmp_path: Path) -> None:
    yaml_path = tmp_path / "data.yaml"
    yaml_path.write_text("names: [solar-panel]\n", encoding="utf-8")
    assert read_names(yaml_path) == ["solar-panel"]

    yaml_path.write_text("names:\n  0: solar-panel\n", encoding="utf-8")
    assert read_names(yaml_path) == ["solar-panel"]


def test_converts_bbox_to_coco(tmp_path: Path) -> None:
    make_split(tmp_path)
    (tmp_path / "train" / "labels" / "panel.txt").write_text(
        "0 0.5 0.5 0.4 0.5\n", encoding="utf-8"
    )

    data, stats, warnings = convert_split(
        tmp_path, "train", ["solar-panel"], strict=True
    )

    assert warnings == []
    assert stats.images == 1
    assert stats.annotations == 1
    assert data["categories"] == [{"id": 1, "name": "solar-panel"}]
    assert data["annotations"][0]["category_id"] == 1
    assert data["annotations"][0]["bbox"] == [30.0, 20.0, 40.0, 40.0]


def test_rejects_unknown_class_in_strict_mode(tmp_path: Path) -> None:
    make_split(tmp_path)
    (tmp_path / "train" / "labels" / "panel.txt").write_text(
        "1 0.5 0.5 0.4 0.5\n", encoding="utf-8"
    )

    with pytest.raises(ValueError, match="outside"):
        convert_split(tmp_path, "train", ["solar-panel"], strict=True)


def test_missing_label_is_reported_as_negative(tmp_path: Path) -> None:
    make_split(tmp_path)
    _, stats, warnings = convert_split(
        tmp_path, "train", ["solar-panel"], strict=True
    )
    assert stats.negative_images == 1
    assert stats.missing_label_files == 1
    assert len(warnings) == 1
