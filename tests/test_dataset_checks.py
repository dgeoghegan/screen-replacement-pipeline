"""Specification for screen_replacement.dataset.checks, using small made-up data (never the real dataset).

Each malformed case must produce exactly one problem, so a failing check is always attributable.
"""
import pytest

from screen_replacement.dataset.checks import problems_in_attribution, problems_in_ground_truth

SIZE = [600, 400]
GOOD_QUAD = [[100, 100], [300, 100], [300, 200], [100, 200]]  # TL, TR, BR, BL
CUT_OFF = [[-100, 100], [300, 100], [300, 200], [-100, 200]]  # runs past the left edge
OTHER_QUAD = [[350, 250], [550, 250], [550, 350], [350, 350]]


def tv(**changes):
    return {"quad": GOOD_QUAD, "truncated": [], "occluded": False, "reflection": False, **changes}


def entry(*tvs, size=SIZE):
    return {"image_size": size, "labeled_at": "2026-01-01T00:00:00Z", "tvs": list(tvs)}


def ground_truth_problems(ground_truth_entry, image_size=SIZE):
    return problems_in_ground_truth({"a.jpg": ground_truth_entry}, {"a.jpg": image_size})


def assert_one_problem(problems, expected_text):
    assert len(problems) == 1, problems
    assert expected_text in problems[0], problems[0]


# The real dataset has no skipped image, no image with several TVs and no label without the reflection flag.
@pytest.mark.parametrize("ground_truth_entry", [
    pytest.param({"image_size": SIZE, "labeled_at": "x", "skipped": True}, id="a skipped image"),
    pytest.param(entry({"quad": GOOD_QUAD, "truncated": [], "occluded": False}), id="reflection flag absent (old label)"),
    pytest.param(entry(tv(), tv(quad=OTHER_QUAD)), id="several TVs"),
])
def test_well_formed_ground_truth_has_no_problems(ground_truth_entry):
    assert ground_truth_problems(ground_truth_entry) == []


@pytest.mark.parametrize("ground_truth, image_sizes, expected", [
    pytest.param({"a.jpg": entry(tv())}, {}, "a.jpg: labeled but no image file", id="an entry without an image"),
    pytest.param({}, {"a.jpg": SIZE}, "a.jpg: image has no ground-truth entry", id="an image without an entry"),
])
def test_entries_and_images_must_match(ground_truth, image_sizes, expected):
    assert_one_problem(problems_in_ground_truth(ground_truth, image_sizes), expected)


def test_image_size_that_differs_from_the_image_is_reported():
    assert_one_problem(ground_truth_problems(entry(tv(), size=[400, 600])), "image_size")


def test_entry_that_is_neither_skipped_nor_has_tvs_is_reported():
    assert_one_problem(ground_truth_problems({"image_size": SIZE}), "neither")


OUTSIDE = [[-300, 100], [-100, 100], [-100, 200], [-300, 200]]


@pytest.mark.parametrize("bad_tv, message", [
    pytest.param(tv(quad=GOOD_QUAD[:3]), "4 [x, y] corners", id="three corners"),
    pytest.param(tv(quad=[[100, 100, 0], *GOOD_QUAD[1:]]), "4 [x, y] corners", id="a corner with three values"),
    pytest.param(tv(quad=[[float("nan"), 100], *GOOD_QUAD[1:]]), "finite numbers", id="a NaN corner"),
    pytest.param(tv(quad=[["100", 100], *GOOD_QUAD[1:]]), "finite numbers", id="a string corner"),
    pytest.param(tv(quad=[[100, 100], [300, 200], [300, 100], [100, 200]]), "not convex", id="crossed (bow tie)"),
    pytest.param(tv(quad=[[100, 100], [300, 100], [200, 150], [100, 200]]), "not convex", id="a reflex corner (arrowhead)"),
    pytest.param(tv(quad=GOOD_QUAD[1:] + GOOD_QUAD[:1]), "TL, TR, BR, BL", id="starts at the wrong corner"),
    pytest.param(tv(quad=[GOOD_QUAD[0], GOOD_QUAD[3], GOOD_QUAD[2], GOOD_QUAD[1]]), "TL, TR, BR, BL", id="counterclockwise"),
    pytest.param(tv(quad=OUTSIDE, truncated=["left"]), "overlap", id="entirely outside the image"),
])
def test_a_malformed_quad_is_reported(bad_tv, message):
    assert_one_problem(ground_truth_problems(entry(bad_tv)), message)


@pytest.mark.parametrize("bad_tv, message", [
    pytest.param(tv(quad=CUT_OFF), "truncated", id="a side is cut off but not listed"),
    pytest.param(tv(truncated=["left"]), "truncated", id="a side is listed but not cut off"),
    pytest.param(tv(truncated="left"), "truncated", id="truncated is not a list"),
    pytest.param(tv(occluded="yes"), "occluded", id="occluded is not a boolean"),
    pytest.param({"quad": GOOD_QUAD, "truncated": [], "reflection": False}, "occluded", id="occluded is missing"),
    pytest.param(tv(reflection=1), "reflection", id="reflection is not a boolean"),
])
def test_the_flags_must_agree_with_the_corners_and_be_well_typed(bad_tv, message):
    assert_one_problem(ground_truth_problems(entry(bad_tv)), message)


def test_every_problem_is_reported_and_names_its_image_and_tv():
    problems = problems_in_ground_truth(
        {"a.jpg": entry(tv(), tv(quad=OTHER_QUAD, occluded="yes")), "b.jpg": entry(tv(reflection=1))},
        {"a.jpg": SIZE, "b.jpg": SIZE, "c.jpg": SIZE},
    )
    assert len(problems) == 3
    assert any(p.startswith("a.jpg tv 1: ") for p in problems)  # the second TV of a.jpg, not the first
    assert any(p.startswith("b.jpg tv 0: ") for p in problems)
    assert any(p.startswith("c.jpg: ") for p in problems)


# ---- attribution -----------------------------------------------------------

def credit(**changes):
    return {"author": "A. Photographer", "source": "unsplash", "license": "Unsplash License", **changes}


@pytest.mark.parametrize("a_credit, field", [
    pytest.param({"source": "own", "license": "CC0-1.0"}, "author", id="author missing"),
    pytest.param(credit(license="  "), "license", id="license empty or only whitespace"),
    pytest.param(credit(author=None), "author", id="author is not a string"),
])
def test_a_required_credit_field_that_is_missing_or_blank_is_reported(a_credit, field):
    assert_one_problem(problems_in_attribution({"a.jpg": a_credit}, ["a.jpg"]), field)


@pytest.mark.parametrize("credits, images, expected", [
    pytest.param({"a.jpg": credit()}, [], "a.jpg: credited but no image file", id="a credit without an image"),
    pytest.param({}, ["a.jpg"], "a.jpg: image has no attribution entry", id="an image without a credit"),
])
def test_credits_and_images_must_match(credits, images, expected):
    assert_one_problem(problems_in_attribution(credits, images), expected)
