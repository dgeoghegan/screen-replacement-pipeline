"""Specification for score.py. Expected values are derived by hand from simple rectangles."""
import pytest
from helpers import (
    ground_truth_for_image,
    ground_truth_for_skipped_image,
    ground_truth_tv,
    prediction_for_image,
    predictions_doc,
    rectangle,
)

from screen_replacement.geometry import visible_iou
from screen_replacement.scoring.score import (
    MATCH_MIN_IOU,
    SCORER_VERSION,
    THRESHOLDS,
    ground_truth_sha,
    score,
)

W, H = 600, 400
TV = rectangle(100, 100, 300, 200)  # 200 x 100


def run(gt_images, pred_images):
    return score(gt_images, predictions_doc(pred_images))


def success(report):
    return [report["success"][str(t)] for t in THRESHOLDS]


def test_thresholds():
    assert THRESHOLDS == (0.5, 0.75, 0.9, 0.95, 0.99)


# ---- headline scoring ------------------------------------------------------

def test_perfect_prediction_passes_every_threshold():
    r = run({"a.jpg": ground_truth_for_image(W, H, ground_truth_tv(TV))}, {"a.jpg": prediction_for_image(W, H, TV)})
    assert (r["tvs"], r["matched"], r["false_positives"]) == (1, 1, 0)
    assert success(r) == [1, 1, 1, 1, 1]
    assert r["mean_iou"] == pytest.approx(1.0)


def test_shifted_prediction_passes_only_the_lower_thresholds():
    # IoU = 180 / 220 = 0.818: passes 0.5 and 0.75 only
    r = run({"a.jpg": ground_truth_for_image(W, H, ground_truth_tv(TV))}, {"a.jpg": prediction_for_image(W, H, rectangle(120, 100, 320, 200))})
    assert success(r) == [1, 1, 0, 0, 0]
    assert r["mean_iou"] == pytest.approx(180 / 220)


def test_missing_prediction_is_a_miss_at_every_threshold():
    r = run({"a.jpg": ground_truth_for_image(W, H, ground_truth_tv(TV))}, {"a.jpg": prediction_for_image(W, H)})
    assert (r["tvs"], r["matched"], r["false_positives"]) == (1, 0, 0)
    assert success(r) == [0, 0, 0, 0, 0]
    assert r["mean_iou"] == 0.0


def test_extra_prediction_is_a_false_positive_and_does_not_change_success():
    r = run({"a.jpg": ground_truth_for_image(W, H, ground_truth_tv(TV))},
            {"a.jpg": prediction_for_image(W, H, TV, rectangle(400, 300, 500, 380))})
    assert (r["tvs"], r["matched"], r["false_positives"]) == (1, 1, 1)
    assert success(r) == [1, 1, 1, 1, 1]


def test_overlap_below_match_gate_is_a_miss_plus_a_false_positive():
    sliver = rectangle(290, 100, 490, 200)  # IoU 10 / 390 ~ 0.026
    assert visible_iou(TV, sliver, W, H) < MATCH_MIN_IOU
    r = run({"a.jpg": ground_truth_for_image(W, H, ground_truth_tv(TV))}, {"a.jpg": prediction_for_image(W, H, sliver)})
    assert (r["matched"], r["false_positives"]) == (0, 1)
    assert success(r) == [0, 0, 0, 0, 0]


def test_two_tvs_are_matched_one_to_one_regardless_of_order():
    a, b = rectangle(50, 50, 200, 130), rectangle(350, 250, 550, 350)
    r = run({"a.jpg": ground_truth_for_image(W, H, ground_truth_tv(a), ground_truth_tv(b))}, {"a.jpg": prediction_for_image(W, H, b, a)})
    assert (r["tvs"], r["matched"], r["false_positives"]) == (2, 2, 0)
    assert success(r) == [2, 2, 2, 2, 2]


def test_one_prediction_cannot_match_two_tvs():
    a, b = rectangle(100, 100, 300, 200), rectangle(110, 100, 310, 200)
    r = run({"a.jpg": ground_truth_for_image(W, H, ground_truth_tv(a), ground_truth_tv(b))}, {"a.jpg": prediction_for_image(W, H, a)})
    assert (r["tvs"], r["matched"]) == (2, 1)


# ---- no-TV images ----------------------------------------------------------

def test_no_tv_image_with_no_detection_is_correct():
    r = run({"a.jpg": ground_truth_for_image(W, H)}, {"a.jpg": prediction_for_image(W, H)})
    assert r["no_tv"] == {"images": 1, "correct": 1}
    assert r["false_positives"] == 0


def test_no_tv_image_with_a_detection_is_wrong_and_a_false_positive():
    r = run({"a.jpg": ground_truth_for_image(W, H)}, {"a.jpg": prediction_for_image(W, H, TV)})
    assert r["no_tv"] == {"images": 1, "correct": 0}
    assert r["false_positives"] == 1


# ---- truncated TVs ---------------------------------------------------------

CUT_OFF = rectangle(-100, 100, 300, 200)  # extends past the left edge


def test_clamped_prediction_of_a_truncated_tv_scores_full_visible_iou_but_disagrees_on_truncation():
    gt = {"a.jpg": ground_truth_for_image(W, H, ground_truth_tv(CUT_OFF, truncated=["left"]))}
    r = run(gt, {"a.jpg": prediction_for_image(W, H, rectangle(0, 100, 300, 200))})
    assert success(r) == [1, 1, 1, 1, 1]
    assert r["truncation"] == {"tvs": 1, "agree": 0}


def test_off_frame_prediction_of_a_truncated_tv_agrees_on_truncation():
    gt = {"a.jpg": ground_truth_for_image(W, H, ground_truth_tv(CUT_OFF, truncated=["left"]))}
    r = run(gt, {"a.jpg": prediction_for_image(W, H, rectangle(-120, 100, 300, 200))})
    assert r["truncation"] == {"tvs": 1, "agree": 1}


def test_truncated_tvs_form_their_own_category():
    gt = {"a.jpg": ground_truth_for_image(W, H, ground_truth_tv(CUT_OFF, truncated=["left"]), ground_truth_tv(rectangle(350, 250, 550, 350)))}
    r = run(gt, {"a.jpg": prediction_for_image(W, H, rectangle(0, 100, 300, 200), rectangle(350, 250, 550, 350))})
    assert r["tvs"] == 2
    assert r["categories"]["truncated"]["tvs"] == 1
    assert r["categories"]["truncated"]["success"]["0.99"] == 1


# ---- categories and exclusions ---------------------------------------------

def test_occluded_tvs_are_counted_in_headline_and_in_their_category():
    r = run({"a.jpg": ground_truth_for_image(W, H, ground_truth_tv(TV, occluded=True))}, {"a.jpg": prediction_for_image(W, H)})
    assert r["tvs"] == 1
    assert r["categories"]["occluded"]["tvs"] == 1
    assert r["categories"]["occluded"]["success"] == {str(t): 0 for t in THRESHOLDS}


def test_reflections_are_excluded_from_the_headline_and_reported_separately():
    gt = {"a.jpg": ground_truth_for_image(W, H, ground_truth_tv(TV), ground_truth_tv(rectangle(350, 250, 550, 350), reflection=True))}
    r = run(gt, {"a.jpg": prediction_for_image(W, H, TV)})
    assert r["tvs"] == 1
    assert r["categories"]["reflection"]["tvs"] == 1
    assert r["categories"]["reflection"]["success"]["0.5"] == 0


def test_prediction_matching_a_reflection_is_not_a_false_positive():
    gt = {"a.jpg": ground_truth_for_image(W, H, ground_truth_tv(TV, reflection=True))}
    r = run(gt, {"a.jpg": prediction_for_image(W, H, TV)})
    assert r["false_positives"] == 0
    assert r["categories"]["reflection"]["success"]["0.99"] == 1


def test_multi_tv_images_form_a_category():
    gt = {"a.jpg": ground_truth_for_image(W, H, ground_truth_tv(rectangle(50, 50, 200, 130)), ground_truth_tv(rectangle(350, 250, 550, 350))),
          "b.jpg": ground_truth_for_image(W, H, ground_truth_tv(TV))}
    r = run(gt, {"a.jpg": prediction_for_image(W, H), "b.jpg": prediction_for_image(W, H, TV)})
    assert r["categories"]["multi_tv"]["tvs"] == 2
    assert r["categories"]["multi_tv"]["success"]["0.5"] == 0


def test_skipped_labels_are_excluded_entirely():
    r = run({"a.jpg": ground_truth_for_skipped_image(W, H)}, {"a.jpg": prediction_for_image(W, H, TV)})
    assert (r["tvs"], r["false_positives"], r["no_tv"]["images"]) == (0, 0, 0)
    assert r["errors"] == []


# ---- errors and mismatched image sets --------------------------------------

def test_errored_image_is_reported_and_not_counted_as_a_miss():
    r = run({"a.jpg": ground_truth_for_image(W, H, ground_truth_tv(TV))}, {"a.jpg": prediction_for_image(W, H, status="error")})
    assert r["errors"] == ["a.jpg"]
    assert r["tvs"] == 0


def test_labeled_image_absent_from_predictions_is_an_error():
    r = run({"a.jpg": ground_truth_for_image(W, H, ground_truth_tv(TV))}, {})
    assert r["errors"] == ["a.jpg"]
    assert r["tvs"] == 0


def test_predictions_for_unlabeled_images_are_ignored_but_listed():
    r = run({}, {"x.jpg": prediction_for_image(W, H, TV)})
    assert r["false_positives"] == 0
    assert r["unlabeled_predictions"] == ["x.jpg"]


def test_image_size_mismatch_is_an_error():
    r = run({"a.jpg": ground_truth_for_image(W, H, ground_truth_tv(TV))}, {"a.jpg": prediction_for_image(H, W, TV)})
    assert r["errors"] == ["a.jpg"]


# ---- details for overlays and reports --------------------------------------

def test_matches_list_records_the_pairing_and_iou():
    a, b = rectangle(50, 50, 200, 130), rectangle(350, 250, 550, 350)
    r = run({"a.jpg": ground_truth_for_image(W, H, ground_truth_tv(a), ground_truth_tv(b))}, {"a.jpg": prediction_for_image(W, H, b, a)})
    pairs = {(m["gt"], m["pred"]) for m in r["matches"]}
    assert pairs == {(0, 1), (1, 0)}
    assert all(m["image"] == "a.jpg" and m["iou"] == pytest.approx(1.0) for m in r["matches"])


# ---- provenance: what the numbers were measured with -----------------------

def labeled(*quads):
    return {"a.jpg": ground_truth_for_image(W, H, *[ground_truth_tv(q) for q in quads])}


def test_report_records_the_scorer_version():
    r = run(labeled(TV), {"a.jpg": prediction_for_image(W, H, TV)})
    assert r["scorer_version"] == SCORER_VERSION
    assert isinstance(SCORER_VERSION, int) and SCORER_VERSION >= 1


def test_report_records_the_match_gate():
    assert run(labeled(TV), {})["match_min_iou"] == MATCH_MIN_IOU


def test_report_records_the_hash_of_the_ground_truth_it_used():
    gt = labeled(TV)
    assert run(gt, {})["gt_sha"] == ground_truth_sha(gt)


def test_ground_truth_hash_is_stable_for_the_same_labels():
    assert ground_truth_sha(labeled(TV)) == ground_truth_sha(labeled(TV))


def test_ground_truth_hash_changes_when_a_corner_moves():
    assert ground_truth_sha(labeled(TV)) != ground_truth_sha(labeled(rectangle(101, 100, 300, 200)))


def test_ground_truth_hash_changes_when_a_flag_changes():
    plain = {"a.jpg": ground_truth_for_image(W, H, ground_truth_tv(TV))}
    occluded = {"a.jpg": ground_truth_for_image(W, H, ground_truth_tv(TV, occluded=True))}
    assert ground_truth_sha(plain) != ground_truth_sha(occluded)


def test_ground_truth_hash_changes_when_an_image_is_added():
    both = {**labeled(TV), "b.jpg": ground_truth_for_image(W, H)}
    assert ground_truth_sha(labeled(TV)) != ground_truth_sha(both)


def test_ground_truth_hash_changes_when_an_image_is_skipped():
    assert ground_truth_sha(labeled(TV)) != ground_truth_sha({"a.jpg": ground_truth_for_skipped_image(W, H)})


def test_ground_truth_hash_ignores_when_the_label_was_saved():
    first = labeled(TV)
    resaved = {"a.jpg": {**first["a.jpg"], "labeled_at": "2030-12-31T23:59:59Z"}}
    assert ground_truth_sha(first) == ground_truth_sha(resaved)


def test_ground_truth_hash_does_not_depend_on_key_order():
    forward = {"a.jpg": ground_truth_for_image(W, H), "b.jpg": ground_truth_for_image(W, H)}
    backward = {"b.jpg": ground_truth_for_image(W, H), "a.jpg": ground_truth_for_image(W, H)}
    assert ground_truth_sha(forward) == ground_truth_sha(backward)


# ---- misses and per-image results (the record is built from these) ---------

def test_missed_counts_headline_tvs_with_no_matching_prediction():
    other = rectangle(350, 250, 550, 350)
    gt = {"a.jpg": ground_truth_for_image(W, H, ground_truth_tv(TV), ground_truth_tv(other))}
    assert run(gt, {"a.jpg": prediction_for_image(W, H, TV)})["missed"] == 1


def test_missed_is_zero_when_everything_is_matched():
    assert run(labeled(TV), {"a.jpg": prediction_for_image(W, H, TV)})["missed"] == 0


def test_unmatched_reflections_are_not_counted_as_missed():
    gt = {"a.jpg": ground_truth_for_image(W, H, ground_truth_tv(TV, reflection=True))}
    assert run(gt, {"a.jpg": prediction_for_image(W, H)})["missed"] == 0


def test_per_image_lists_the_iou_of_each_tv_in_label_order():
    other = rectangle(350, 250, 550, 350)
    gt = {"a.jpg": ground_truth_for_image(W, H, ground_truth_tv(TV), ground_truth_tv(other))}
    entry = run(gt, {"a.jpg": prediction_for_image(W, H, TV)})["per_image"]["a.jpg"]
    assert entry["ious"] == [pytest.approx(1.0), 0.0]
    assert (entry["missed"], entry["false_positives"]) == (1, 0)


def test_per_image_counts_false_positives():
    entry = run(labeled(TV), {"a.jpg": prediction_for_image(W, H, TV, rectangle(400, 300, 500, 380))})["per_image"]["a.jpg"]
    assert entry["false_positives"] == 1


def test_per_image_keeps_reflection_ious_apart_from_the_headline_ones():
    gt = {"a.jpg": ground_truth_for_image(W, H, ground_truth_tv(TV), ground_truth_tv(rectangle(350, 250, 550, 350), reflection=True))}
    entry = run(gt, {"a.jpg": prediction_for_image(W, H, TV)})["per_image"]["a.jpg"]
    assert entry["ious"] == [pytest.approx(1.0)]
    assert entry["reflection_ious"] == [0.0]


def test_per_image_has_an_entry_for_a_no_tv_image_and_omits_errors_and_skipped_images():
    gt = {"none.jpg": ground_truth_for_image(W, H),
          "err.jpg": ground_truth_for_image(W, H, ground_truth_tv(TV)),
          "skip.jpg": ground_truth_for_skipped_image(W, H)}
    per_image = run(gt, {"none.jpg": prediction_for_image(W, H), "err.jpg": prediction_for_image(W, H, status="error")})["per_image"]
    assert list(per_image) == ["none.jpg"]
    assert per_image["none.jpg"]["ious"] == []


# ---- runs on a subset of the images ----------------------------------------

def two_labeled():
    return {"a.jpg": ground_truth_for_image(W, H, ground_truth_tv(TV)),
            "b.jpg": ground_truth_for_image(W, H, ground_truth_tv(TV))}


def test_a_run_that_selected_a_subset_is_scored_only_on_that_subset():
    predictions = predictions_doc({"a.jpg": prediction_for_image(W, H, TV)}, selected=["a.jpg"])
    r = score(two_labeled(), predictions)
    assert (r["tvs"], r["errors"]) == (1, [])


def test_a_run_with_no_record_of_its_selection_is_scored_against_every_label():
    r = score(two_labeled(), predictions_doc({"a.jpg": prediction_for_image(W, H, TV)}))
    assert r["errors"] == ["b.jpg"]


def test_a_selected_image_missing_from_the_predictions_is_still_an_error():
    predictions = predictions_doc({"a.jpg": prediction_for_image(W, H, TV)}, selected=["a.jpg", "b.jpg"])
    assert score(two_labeled(), predictions)["errors"] == ["b.jpg"]


def test_the_ground_truth_hash_covers_only_the_selected_images():
    pred_images = {"a.jpg": prediction_for_image(W, H, TV)}
    subset = score(two_labeled(), predictions_doc(pred_images, selected=["a.jpg"]))
    everything = score(two_labeled(), predictions_doc(pred_images, selected=["a.jpg", "b.jpg"]))
    assert subset["gt_sha"] == ground_truth_sha({"a.jpg": two_labeled()["a.jpg"]})
    assert subset["gt_sha"] != everything["gt_sha"]
    assert everything["gt_sha"] == ground_truth_sha(two_labeled())


def test_selected_images_without_a_label_are_listed_not_scored():
    predictions = predictions_doc({"x.jpg": prediction_for_image(W, H, TV)}, selected=["x.jpg"])
    r = score({}, predictions)
    assert r["unlabeled_predictions"] == ["x.jpg"] and r["tvs"] == 0
