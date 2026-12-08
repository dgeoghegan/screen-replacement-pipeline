"""Specification for reporting/record.py: one self-contained record per run, joined from the run's files.

Routes and costs are derived from the Gemini token log. Each row's comment is "<kind>:<image>", written by the
detector: detect_tv_fallback (YOLO found nothing), classify_tv (one per try), refine_tv (OpenCV found no quad),
confirm_tv (one per candidate quad).
"""
import json

import pytest
from helpers import (
    ground_truth_for_image,
    ground_truth_for_skipped_image,
    ground_truth_tv,
    prediction_for_image,
    predictions_doc,
    rectangle,
)

from screen_replacement.reporting.record import build_record, main, read_token_rows
from screen_replacement.scoring.score import score

W, H = 600, 400
TV = rectangle(100, 100, 300, 200)
OTHER = rectangle(350, 250, 550, 350)


def token_row(kind, image="a.jpg", prompt=100, candidates=10, run_id="test"):
    return {"timestamp": "2026-12-08T00:00:00+00:00", "run_id": run_id, "comment": f"{kind}:{image}",
            "prompt_tokens": prompt, "candidates_tokens": candidates,
            "total_tokens": None if prompt is None else prompt + candidates}


def make_record(gt, pred_images, rows=(), selected=None):
    predictions = predictions_doc(pred_images, selected)
    return build_record(predictions, score(gt, predictions), list(rows))


def one_tv(**flags):
    return {"a.jpg": ground_truth_for_image(W, H, ground_truth_tv(TV, **flags))}


def found():
    return {"a.jpg": prediction_for_image(W, H, TV)}


# ---- identity ---------------------------------------------------------------

def test_record_carries_the_run_identity_and_the_scoring_provenance():
    record = make_record(one_tv(), found())
    assert record["schema_version"] == 1
    assert record["run"]["run_id"] == "test" and record["run"]["git_commit"] == "abc1234"
    assert {"gt_sha", "scorer_version", "match_min_iou", "thresholds"} <= set(record["scoring"])


# ---- headline ---------------------------------------------------------------

def test_headline_has_the_counts_and_success_rates():
    other = rectangle(350, 250, 550, 350)
    gt = {"a.jpg": ground_truth_for_image(W, H, ground_truth_tv(TV), ground_truth_tv(other))}
    headline = make_record(gt, {"a.jpg": prediction_for_image(W, H, TV, rectangle(10, 300, 60, 380))})["headline"]
    assert (headline["tvs"], headline["matched"], headline["missed"], headline["false_positives"]) == (2, 1, 1, 1)
    assert headline["success"]["0.99"] == 1
    assert headline["mean_iou"] == pytest.approx(0.5)


def test_headline_reports_no_tv_accuracy_errors_and_truncation():
    gt = {"none.jpg": ground_truth_for_image(W, H), "err.jpg": ground_truth_for_image(W, H, ground_truth_tv(TV))}
    headline = make_record(gt, {"none.jpg": prediction_for_image(W, H),
                                "err.jpg": prediction_for_image(W, H, status="error")})["headline"]
    assert headline["no_tv"] == {"images": 1, "correct": 1}
    assert headline["errors"] == 1
    assert headline["truncation"] == {"tvs": 0, "agree": 0}


def test_record_includes_each_categorys_counts_and_successes():
    categories = make_record(one_tv(occluded=True), found())["categories"]
    assert categories["occluded"]["tvs"] == 1 and categories["occluded"]["success"]["0.99"] == 1
    assert categories["reflection"]["tvs"] == 0 and categories["truncated"]["tvs"] == 0


def test_record_of_a_subset_run_covers_only_the_selected_images():
    gt = {"a.jpg": ground_truth_for_image(W, H, ground_truth_tv(TV)),
          "b.jpg": ground_truth_for_image(W, H, ground_truth_tv(TV))}
    record = make_record(gt, {"a.jpg": prediction_for_image(W, H, TV)}, selected=["a.jpg"])
    assert list(record["per_image"]) == ["a.jpg"] and record["headline"]["errors"] == 0


# ---- per image --------------------------------------------------------------

def test_per_image_iou_for_a_found_tv_and_a_missed_tv():
    gt = {"found.jpg": ground_truth_for_image(W, H, ground_truth_tv(TV)),
          "missed.jpg": ground_truth_for_image(W, H, ground_truth_tv(TV))}
    per_image = make_record(gt, {"found.jpg": prediction_for_image(W, H, TV),
                                 "missed.jpg": prediction_for_image(W, H)})["per_image"]
    assert per_image["found.jpg"]["iou"] == pytest.approx(1.0)
    assert (per_image["missed.jpg"]["iou"], per_image["missed.jpg"]["missed"]) == (0.0, 1)


def test_per_image_iou_of_a_multi_tv_image_is_the_mean():
    gt = {"a.jpg": ground_truth_for_image(W, H, ground_truth_tv(TV), ground_truth_tv(OTHER))}
    assert make_record(gt, {"a.jpg": prediction_for_image(W, H, TV)})["per_image"]["a.jpg"]["iou"] == pytest.approx(0.5)


def test_per_image_iou_is_null_for_no_tv_images_and_reflection_only_images():
    gt = {"none.jpg": ground_truth_for_image(W, H),
          "mirror.jpg": ground_truth_for_image(W, H, ground_truth_tv(TV, reflection=True))}
    per_image = make_record(gt, {"none.jpg": prediction_for_image(W, H), "mirror.jpg": prediction_for_image(W, H, TV)})["per_image"]
    assert per_image["none.jpg"]["iou"] is None and per_image["mirror.jpg"]["iou"] is None


def test_errored_image_is_listed_with_its_status_and_no_iou():
    record = make_record(one_tv(), {"a.jpg": prediction_for_image(W, H, status="error")})
    assert record["per_image"]["a.jpg"]["status"] == "error"
    assert record["per_image"]["a.jpg"]["iou"] is None


def test_image_missing_from_the_predictions_is_listed_as_an_error():
    assert make_record(one_tv(), {})["per_image"]["a.jpg"]["status"] == "error"


def test_skipped_images_are_not_listed():
    gt = {"skip.jpg": ground_truth_for_skipped_image(W, H)}
    assert make_record(gt, {})["per_image"] == {}


# ---- routes derived from the token log --------------------------------------

def route_of(rows, pred_images=None):
    return make_record(one_tv(), pred_images or found(), rows)["per_image"]["a.jpg"]["route"]


def test_yolo_box_with_an_opencv_quad_is_the_plain_route():
    route = route_of([token_row("classify_tv"), token_row("confirm_tv")])
    assert route == {"bbox_source": "yolo", "quad_source": "cv2", "tries": 1, "retries": 0, "confirm_calls": 1}


def test_a_refine_call_on_the_first_try_means_the_quad_came_from_gemini():
    route = route_of([token_row("classify_tv"), token_row("refine_tv"), token_row("confirm_tv")])
    assert route["quad_source"] == "gemini"


def test_a_detect_fallback_call_means_yolo_found_nothing():
    route = route_of([token_row("detect_tv_fallback"), token_row("classify_tv"), token_row("confirm_tv")])
    assert route["bbox_source"] == "gemini_fallback"


def test_a_refine_call_among_several_tries_leaves_the_quad_source_unclear():
    rows = [token_row("classify_tv"), token_row("refine_tv"), token_row("confirm_tv"),
            token_row("classify_tv"), token_row("confirm_tv")]
    route = route_of(rows)
    assert (route["quad_source"], route["tries"], route["retries"]) == ("unclear", 2, 1)


def test_quad_source_is_null_when_no_tv_was_predicted():
    route = route_of([token_row("classify_tv")], {"a.jpg": prediction_for_image(W, H)})
    assert route["quad_source"] is None and route["bbox_source"] == "yolo"


def test_images_with_no_log_rows_have_no_route():
    assert route_of([]) is None


def test_rows_for_other_images_and_other_runs_are_ignored():
    rows = [token_row("detect_tv_fallback", image="b.jpg"), token_row("detect_tv_fallback", run_id="other"),
            token_row("classify_tv"), token_row("confirm_tv")]
    assert route_of(rows)["bbox_source"] == "yolo"


# ---- cost -------------------------------------------------------------------

def test_per_image_calls_and_tokens_are_summed():
    rows = [token_row("classify_tv", prompt=100, candidates=10), token_row("confirm_tv", prompt=200, candidates=20)]
    entry = make_record(one_tv(), found(), rows)["per_image"]["a.jpg"]
    assert entry["gemini_calls"] == 2
    assert entry["tokens"] == {"prompt": 300, "candidates": 30, "total": 330}


def test_run_cost_totals_calls_and_tokens_by_kind():
    rows = [token_row("classify_tv"), token_row("classify_tv", image="b.jpg"), token_row("confirm_tv", prompt=200, candidates=20)]
    cost = make_record(one_tv(), found(), rows)["cost"]
    assert cost["gemini_calls"] == 3
    assert cost["tokens"] == {"prompt": 400, "candidates": 40, "total": 440}
    assert cost["by_kind"]["classify_tv"] == {"calls": 2, "tokens": 220}
    assert cost["by_kind"]["confirm_tv"] == {"calls": 1, "tokens": 220}


def test_cost_ignores_rows_from_other_runs():
    cost = make_record(one_tv(), found(), [token_row("classify_tv", run_id="other")])["cost"]
    assert cost["gemini_calls"] == 0 and cost["tokens"]["total"] == 0


def test_missing_token_counts_are_treated_as_zero():
    cost = make_record(one_tv(), found(), [token_row("classify_tv", prompt=None)])["cost"]
    assert cost["gemini_calls"] == 1 and cost["tokens"]["total"] == 0


def test_a_run_with_no_gemini_calls_has_zero_cost():
    cost = make_record(one_tv(), found())["cost"]
    assert cost["gemini_calls"] == 0 and cost["by_kind"] == {}


# ---- reading the token log --------------------------------------------------

def test_read_token_rows_reads_every_row_and_skips_blank_lines(tmp_path):
    log = tmp_path / "token_usage.jsonl"
    log.write_text(json.dumps(token_row("classify_tv")) + "\n\n" + json.dumps(token_row("confirm_tv")) + "\n")
    assert [r["comment"] for r in read_token_rows(log)] == ["classify_tv:a.jpg", "confirm_tv:a.jpg"]


def test_read_token_rows_of_a_missing_log_is_empty(tmp_path):
    assert read_token_rows(tmp_path / "missing.jsonl") == []


# ---- command line -----------------------------------------------------------

def write_run(tmp_path, with_per_image=True):
    gt = one_tv()
    predictions = predictions_doc(found())
    report = score(gt, predictions)
    if not with_per_image:
        del report["per_image"]
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "predictions.json").write_text(json.dumps(predictions))
    (run_dir / "score.json").write_text(json.dumps(report))
    log = tmp_path / "token_usage.jsonl"
    log.write_text(json.dumps(token_row("classify_tv")) + "\n")
    return run_dir, log


def test_main_writes_record_json_into_the_run_folder(tmp_path):
    run_dir, log = write_run(tmp_path)
    main(["--run-dir", str(run_dir), "--logs", str(log)])
    text = (run_dir / "record.json").read_text()
    record = json.loads(text)
    assert record["run"]["run_id"] == "test" and record["cost"]["gemini_calls"] == 1
    assert text == json.dumps(record, indent=2, sort_keys=True) + "\n"


def test_main_refuses_a_score_file_from_before_per_image_results_existed(tmp_path):
    run_dir, log = write_run(tmp_path, with_per_image=False)
    with pytest.raises(SystemExit, match="per_image"):
        main(["--run-dir", str(run_dir), "--logs", str(log)])
