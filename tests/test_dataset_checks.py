"""Specification for screen_replacement.dataset.checks, using small made-up data (never the real dataset).

Each malformed case must produce exactly one problem, so a failing check is always attributable.
"""
import pytest

from screen_replacement.dataset.checks import problems_in_attribution, problems_in_ground_truth

SIZE = [600, 400]
GOOD_QUAD = [[100, 100], [300, 100], [300, 200], [100, 200]]  # TL, TR, BR, BL


def tv(**changes):
    return {"quad": GOOD_QUAD, "truncated": [], "occluded": False, "reflection": False, **changes}


def entry(*tvs, size=SIZE):
    return {"image_size": size, "labeled_at": "2026-01-01T00:00:00Z", "tvs": list(tvs)}


def ground_truth_problems(ground_truth_entry, image_size=SIZE):
    return problems_in_ground_truth({"a.jpg": ground_truth_entry}, {"a.jpg": image_size})


def assert_one_problem(problems, expected_text):
    assert len(problems) == 1, problems
    assert expected_text in problems[0], problems[0]


# ---- ground truth: well-formed data produces no problems -------------------

CUT_OFF = [[-100, 100], [300, 100], [300, 200], [-100, 200]]  # runs past the left edge
OTHER_QUAD = [[350, 250], [550, 250], [550, 350], [350, 350]]


@pytest.mark.parametrize("ground_truth_entry", [
    pytest.param(entry(tv()), id="a plain TV"),
    pytest.param(entry(), id="an image without TVs"),
    pytest.param({"image_size": SIZE, "labeled_at": "x", "skipped": True}, id="a skipped image"),
    pytest.param(entry({"quad": GOOD_QUAD, "truncated": [], "occluded": False}), id="reflection flag absent (old label)"),
    pytest.param(entry(tv(quad=CUT_OFF, truncated=["left"])), id="a truncated TV with a matching list"),
    pytest.param(entry(tv(), tv(quad=OTHER_QUAD)), id="several TVs"),
])
def test_well_formed_ground_truth_has_no_problems(ground_truth_entry):
    assert ground_truth_problems(ground_truth_entry) == []


# ---- ground truth: the image set -------------------------------------------

def test_entry_without_an_image_is_reported():
    problems = problems_in_ground_truth({"a.jpg": entry(tv())}, {})
    assert_one_problem(problems, "a.jpg: labeled but no image file")


def test_image_without_an_entry_is_reported():
    problems = problems_in_ground_truth({}, {"a.jpg": SIZE})
    assert_one_problem(problems, "a.jpg: image has no ground-truth entry")


def test_image_size_that_differs_from_the_image_is_reported():
    assert_one_problem(ground_truth_problems(entry(tv(), size=[400, 600])), "image_size")


def test_entry_that_is_neither_skipped_nor_has_tvs_is_reported():
    assert_one_problem(ground_truth_problems({"image_size": SIZE}), "neither")


# ---- ground truth: quads ---------------------------------------------------

@pytest.mark.parametrize("quad", [
    pytest.param(GOOD_QUAD[:3], id="three corners"),
    pytest.param([[100, 100, 0], *GOOD_QUAD[1:]], id="a corner with three values"),
])
def test_a_quad_without_four_xy_corners_is_reported(quad):
    assert_one_problem(ground_truth_problems(entry(tv(quad=quad))), "4 [x, y] corners")


@pytest.mark.parametrize("bad_corner", [
    pytest.param([float("nan"), 100], id="NaN"),
    pytest.param([float("inf"), 100], id="infinity"),
    pytest.param(["100", 100], id="a string"),
])
def test_a_corner_that_is_not_a_finite_number_is_reported(bad_corner):
    assert_one_problem(ground_truth_problems(entry(tv(quad=[bad_corner, *GOOD_QUAD[1:]]))), "finite numbers")


@pytest.mark.parametrize("quad", [
    pytest.param([[100, 100], [300, 200], [300, 100], [100, 200]], id="crossed (bow tie)"),
    pytest.param([[100, 100], [300, 100], [200, 150], [100, 200]], id="a reflex corner (arrowhead)"),
])
def test_a_quad_that_is_not_convex_is_reported(quad):
    assert_one_problem(ground_truth_problems(entry(tv(quad=quad))), "not convex")


@pytest.mark.parametrize("quad", [
    pytest.param(GOOD_QUAD[1:] + GOOD_QUAD[:1], id="starts at the wrong corner"),
    pytest.param([GOOD_QUAD[0], GOOD_QUAD[3], GOOD_QUAD[2], GOOD_QUAD[1]], id="counterclockwise"),
])
def test_a_quad_not_stored_clockwise_from_the_top_left_is_reported(quad):
    assert_one_problem(ground_truth_problems(entry(tv(quad=quad))), "TL, TR, BR, BL")


def test_quad_entirely_outside_the_image_is_reported():
    outside = [[-300, 100], [-100, 100], [-100, 200], [-300, 200]]
    assert_one_problem(ground_truth_problems(entry(tv(quad=outside, truncated=["left"]))), "overlap")


# ---- ground truth: flags ---------------------------------------------------

@pytest.mark.parametrize("changes", [
    pytest.param({"quad": CUT_OFF, "truncated": []}, id="a side is cut off but not listed"),
    pytest.param({"truncated": ["left"]}, id="a side is listed but not cut off"),
])
def test_a_truncated_list_that_disagrees_with_the_corners_is_reported(changes):
    assert_one_problem(ground_truth_problems(entry(tv(**changes))), "truncated")


def test_truncated_that_is_not_a_list_is_reported():
    assert_one_problem(ground_truth_problems(entry(tv(truncated="left"))), "truncated")


@pytest.mark.parametrize("bad_tv", [
    pytest.param(tv(occluded="yes"), id="not a boolean"),
    pytest.param({"quad": GOOD_QUAD, "truncated": [], "reflection": False}, id="missing"),
])
def test_occluded_must_be_true_or_false(bad_tv):
    assert_one_problem(ground_truth_problems(entry(bad_tv)), "occluded")


def test_reflection_that_is_not_a_boolean_is_reported():
    assert_one_problem(ground_truth_problems(entry(tv(reflection=1))), "reflection")


# ---- ground truth: messages ------------------------------------------------

def test_problem_messages_name_the_image_and_the_tv():
    problems = ground_truth_problems(entry(tv(), tv(quad=OTHER_QUAD, occluded="yes")))
    assert len(problems) == 1
    assert problems[0].startswith("a.jpg tv 1: ")


def test_every_problem_is_reported_not_just_the_first():
    problems = problems_in_ground_truth(
        {"a.jpg": entry(tv(occluded="yes")), "b.jpg": entry(tv(reflection=1))},
        {"a.jpg": SIZE, "b.jpg": SIZE, "c.jpg": SIZE},
    )
    assert len(problems) == 3


# ---- attribution -----------------------------------------------------------

def credit(**changes):
    return {"author": "A. Photographer", "source": "unsplash", "license": "Unsplash License", **changes}


@pytest.mark.parametrize("a_credit", [
    pytest.param(credit(author_url="https://x.example/a", source_url="http://x.example/p",
                        license_url="https://x.example/l"), id="all fields"),
    pytest.param({"author": "Me", "source": "own", "license": "CC0-1.0"}, id="own photo, required fields only"),
])
def test_well_formed_credits_have_no_problems(a_credit):
    assert problems_in_attribution({"a.jpg": a_credit}, ["a.jpg"]) == []


@pytest.mark.parametrize("a_credit, field", [
    pytest.param({"source": "own", "license": "CC0-1.0"}, "author", id="author missing"),
    pytest.param(credit(source=""), "source", id="source empty"),
    pytest.param(credit(license="  "), "license", id="license only whitespace"),
    pytest.param(credit(author=None), "author", id="author is not a string"),
])
def test_a_required_credit_field_that_is_missing_or_blank_is_reported(a_credit, field):
    assert_one_problem(problems_in_attribution({"a.jpg": a_credit}, ["a.jpg"]), field)


def test_url_without_http_scheme_is_reported():
    problems = problems_in_attribution({"a.jpg": credit(author_url="unsplash.com/@x")}, ["a.jpg"])
    assert_one_problem(problems, "author_url")


def test_credit_without_an_image_is_reported():
    assert_one_problem(problems_in_attribution({"a.jpg": credit()}, []), "a.jpg: credited but no image file")


def test_image_without_a_credit_is_reported():
    assert_one_problem(problems_in_attribution({}, ["a.jpg"]), "a.jpg: image has no attribution entry")


def test_every_attribution_problem_is_reported():
    problems = problems_in_attribution({"a.jpg": credit(source=""), "b.jpg": credit(license="")}, ["a.jpg", "b.jpg", "c.jpg"])
    assert len(problems) == 3
