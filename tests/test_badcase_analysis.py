from types import SimpleNamespace

from scripts.make_badcase_notes_from_pkl import analyze


def test_analyze_supports_dictionary_samples() -> None:
    sample = {
        "img_id": 1,
        "img_path": "panel.jpg",
        "pred_instances": {
            "bboxes": [[10, 10, 30, 30], [50, 50, 70, 70]],
            "scores": [0.9, 0.8],
        },
        "gt_instances": {"bboxes": [[10, 10, 30, 30]]},
    }
    result = analyze(sample, score_thr=0.25, iou_thr=0.5)
    assert result["matched_count"] == 1
    assert result["fp_count"] == 1
    assert result["fn_count"] == 0


def test_analyze_supports_object_samples() -> None:
    sample = SimpleNamespace(
        img_id=2,
        img_path="missing.jpg",
        pred_instances=SimpleNamespace(bboxes=[], scores=[]),
        gt_instances=SimpleNamespace(bboxes=[[0, 0, 10, 10]]),
    )
    result = analyze(sample, score_thr=0.25, iou_thr=0.5)
    assert result["pred_count"] == 0
    assert result["fn_count"] == 1
