"""Hand-checkable tests for the COCO audit tools."""

from llm_auditor import (
    bbox_area_stats,
    class_imbalance_report,
    find_small_boxes,
    training_summary,
)


COCO = {
    "images": [
        {"id": 1, "file_name": "one.jpg", "width": 100, "height": 100},
        {"id": 2, "file_name": "two.jpg", "width": 200, "height": 100},
    ],
    "categories": [
        {"id": 1, "name": "chip"},
        {"id": 2, "name": "capacitor"},
    ],
    "annotations": [
        {"id": 10, "image_id": 1, "category_id": 1, "bbox": [0, 0, 2, 5]},
        {"id": 11, "image_id": 1, "category_id": 1, "bbox": [1, 1, 10, 10]},
        {"id": 12, "image_id": 2, "category_id": 2, "bbox": [0, 0, 20, 5]},
    ],
}


def test_find_small_boxes_counts_relative_image_area() -> None:
    report = find_small_boxes(max_relative_area=0.001, coco=COCO)

    assert report["count"] == 1
    assert report["share_of_all_boxes"] == 1 / 3
    assert report["smallest"][0] == {
        "annotation_id": 10,
        "file_name": "one.jpg",
        "category": "chip",
        "w": 2.0,
        "h": 5.0,
        "area": 10.0,
        "relative_area": 0.001,
    }


def test_class_imbalance_counts_and_ratio() -> None:
    report = class_imbalance_report(coco=COCO)

    assert report["classes"]["chip"] == {"count": 2, "percentage": 2 / 3 * 100}
    assert report["classes"]["capacitor"] == {"count": 1, "percentage": 1 / 3 * 100}
    assert report["imbalance_ratio"] == 2
    assert report["most_common"] == "chip"
    assert report["least_common"] == "capacitor"


def test_bbox_area_stats_use_width_times_height() -> None:
    report = bbox_area_stats(coco=COCO)

    assert report["count"] == 3
    assert report["min"] == 10
    assert report["max"] == 100
    assert report["mean"] == 70
    assert report["median"] == 100
    assert bbox_area_stats("chip", coco=COCO)["count"] == 2


def test_training_summary_reports_missing_log(tmp_path) -> None:
    result = training_summary(tmp_path / "metrics.jsonl")

    assert result["available"] is False
    assert "no metrics log found" in result["message"].lower()
