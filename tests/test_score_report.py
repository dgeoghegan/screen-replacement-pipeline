"""Specification for the readable summary and the command line of scoring/score.py."""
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

from screen_replacement.scoring.score import format_summary, main, score

W, H = 600, 400
TV_A = rectangle(100, 100, 300, 200)
TV_B = rectangle(350, 250, 550, 350)


def summary_for(gt_images, pred_images):
    return format_summary(score(gt_images, predictions_doc(pred_images)))


def test_summary_shows_success_counts_and_percentages_for_every_threshold():
    gt = {"a.jpg": ground_truth_for_image(W, H, ground_truth_tv(TV_A)),
          "b.jpg": ground_truth_for_image(W, H, ground_truth_tv(TV_B))}
    text = summary_for(gt, {"a.jpg": prediction_for_image(W, H, TV_A), "b.jpg": prediction_for_image(W, H)})
    for threshold in ("0.5", "0.75", "0.9", "0.95", "0.99"):
        assert f"IoU >= {threshold}: 1/2 (50.0%)" in text


def test_summary_without_any_tvs_does_not_divide_by_zero():
    gt = {"a.jpg": ground_truth_for_image(W, H)}
    text = summary_for(gt, {"a.jpg": prediction_for_image(W, H)})
    assert "IoU >= 0.5: 0/0 (n/a)" in text


def test_summary_reports_false_positives_errors_and_no_tv_accuracy():
    gt = {"a.jpg": ground_truth_for_image(W, H),
          "b.jpg": ground_truth_for_image(W, H),
          "c.jpg": ground_truth_for_image(W, H, ground_truth_tv(TV_A))}
    text = summary_for(gt, {"a.jpg": prediction_for_image(W, H, TV_A),
                            "b.jpg": prediction_for_image(W, H),
                            "c.jpg": prediction_for_image(W, H, status="error")})
    assert "false positives: 1" in text
    assert "errors: 1" in text
    assert "no-TV images: 1/2 correct" in text
    assert "c.jpg" in text  # the image that errored is named


def write_inputs(tmp_path):
    ground_truth = {"a.jpg": ground_truth_for_image(W, H, ground_truth_tv(TV_A)),
                    "skip.jpg": ground_truth_for_skipped_image(W, H)}
    predictions = predictions_doc({"a.jpg": prediction_for_image(W, H, TV_A)})
    (tmp_path / "ground_truth.json").write_text(json.dumps(ground_truth))
    (tmp_path / "predictions.json").write_text(json.dumps(predictions))


@pytest.mark.parametrize("out_name", [
    pytest.param(None, id="score.json beside the predictions"),
    pytest.param("elsewhere/report.json", id="--out overrides the path"),
])
def test_main_writes_the_report_and_prints_the_summary(tmp_path, capsys, out_name):
    write_inputs(tmp_path)
    args = ["--ground-truth", str(tmp_path / "ground_truth.json"), "--predictions", str(tmp_path / "predictions.json")]
    report_path = tmp_path / (out_name or "score.json")
    if out_name:
        args += ["--out", str(report_path)]
    main(args)
    report = json.loads(report_path.read_text())
    assert report["tvs"] == 1 and report["success"]["0.99"] == 1
    assert "IoU >= 0.5: 1/1 (100.0%)" in capsys.readouterr().out
    assert (tmp_path / "score.json").exists() is (out_name is None)


def test_main_score_json_is_sorted_with_a_trailing_newline(tmp_path):
    write_inputs(tmp_path)
    main(["--ground-truth", str(tmp_path / "ground_truth.json"), "--predictions", str(tmp_path / "predictions.json")])
    text = (tmp_path / "score.json").read_text()
    assert text.endswith("\n") and text == json.dumps(json.loads(text), indent=2, sort_keys=True) + "\n"


def test_main_only_scores_images_whose_name_contains_the_text(tmp_path, capsys):
    ground_truth = {"alpha.jpg": ground_truth_for_image(W, H, ground_truth_tv(TV_A)),
                    "beta.jpg": ground_truth_for_image(W, H, ground_truth_tv(TV_B))}
    predictions = predictions_doc({"alpha.jpg": prediction_for_image(W, H, TV_A)})
    (tmp_path / "ground_truth.json").write_text(json.dumps(ground_truth))
    (tmp_path / "predictions.json").write_text(json.dumps(predictions))
    main(["--ground-truth", str(tmp_path / "ground_truth.json"),
          "--predictions", str(tmp_path / "predictions.json"), "--only", "alpha"])
    report = json.loads((tmp_path / "score.json").read_text())
    assert report["tvs"] == 1 and report["errors"] == []


def test_summary_shortens_a_long_list_of_errored_images():
    gt = {f"img{i:02d}.jpg": ground_truth_for_image(W, H, ground_truth_tv(TV_A)) for i in range(12)}
    text = summary_for(gt, {})
    assert "img00.jpg" in text and "(+7 more)" in text and "img11.jpg" not in text


def test_main_only_hashes_the_ground_truth_that_was_actually_scored(tmp_path):
    ground_truth = {"alpha.jpg": ground_truth_for_image(W, H, ground_truth_tv(TV_A)),
                    "beta.jpg": ground_truth_for_image(W, H, ground_truth_tv(TV_B))}
    (tmp_path / "ground_truth.json").write_text(json.dumps(ground_truth))
    (tmp_path / "predictions.json").write_text(json.dumps(predictions_doc({})))
    base = ["--ground-truth", str(tmp_path / "ground_truth.json"), "--predictions", str(tmp_path / "predictions.json")]
    main([*base, "--out", str(tmp_path / "all.json")])
    main([*base, "--out", str(tmp_path / "subset.json"), "--only", "alpha"])
    shas = [json.loads((tmp_path / name).read_text())["gt_sha"] for name in ("all.json", "subset.json")]
    assert shas[0] != shas[1]
