"""Specification for screen_replacement.dataset.checks, using small made-up data (never the real dataset).

Each malformed case must produce exactly one problem, so a failing check is always attributable.
"""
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

def test_well_formed_tv_has_no_problems():
    assert ground_truth_problems(entry(tv())) == []


def test_image_without_tvs_has_no_problems():
    assert ground_truth_problems(entry()) == []


def test_skipped_image_has_no_problems():
    assert ground_truth_problems({"image_size": SIZE, "labeled_at": "x", "skipped": True}) == []


def test_reflection_flag_may_be_absent():
    old_style = {"quad": GOOD_QUAD, "truncated": [], "occluded": False}
    assert ground_truth_problems(entry(old_style)) == []


def test_truncated_tv_with_matching_list_has_no_problems():
    cut_off = [[-100, 100], [300, 100], [300, 200], [-100, 200]]
    assert ground_truth_problems(entry(tv(quad=cut_off, truncated=["left"]))) == []


def test_several_tvs_have_no_problems():
    other = [[350, 250], [550, 250], [550, 350], [350, 350]]
    assert ground_truth_problems(entry(tv(), tv(quad=other))) == []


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

def test_quad_with_three_corners_is_reported():
    assert_one_problem(ground_truth_problems(entry(tv(quad=GOOD_QUAD[:3]))), "4 [x, y] corners")


def test_quad_corner_with_three_values_is_reported():
    quad = [[100, 100, 0], *GOOD_QUAD[1:]]
    assert_one_problem(ground_truth_problems(entry(tv(quad=quad))), "4 [x, y] corners")


def test_nan_corner_is_reported():
    quad = [[float("nan"), 100], *GOOD_QUAD[1:]]
    assert_one_problem(ground_truth_problems(entry(tv(quad=quad))), "finite numbers")


def test_infinite_corner_is_reported():
    quad = [[float("inf"), 100], *GOOD_QUAD[1:]]
    assert_one_problem(ground_truth_problems(entry(tv(quad=quad))), "finite numbers")


def test_non_numeric_corner_is_reported():
    quad = [["100", 100], *GOOD_QUAD[1:]]
    assert_one_problem(ground_truth_problems(entry(tv(quad=quad))), "finite numbers")


def test_crossed_quad_is_reported_as_not_convex():
    bow_tie = [[100, 100], [300, 200], [300, 100], [100, 200]]
    assert_one_problem(ground_truth_problems(entry(tv(quad=bow_tie))), "not convex")


def test_quad_with_a_reflex_corner_is_reported_as_not_convex():
    arrowhead = [[100, 100], [300, 100], [200, 150], [100, 200]]
    assert_one_problem(ground_truth_problems(entry(tv(quad=arrowhead))), "not convex")


def test_quad_starting_at_the_wrong_corner_is_reported():
    rotated = GOOD_QUAD[1:] + GOOD_QUAD[:1]
    assert_one_problem(ground_truth_problems(entry(tv(quad=rotated))), "TL, TR, BR, BL")


def test_counterclockwise_quad_is_reported():
    reversed_order = [GOOD_QUAD[0], GOOD_QUAD[3], GOOD_QUAD[2], GOOD_QUAD[1]]
    assert_one_problem(ground_truth_problems(entry(tv(quad=reversed_order))), "TL, TR, BR, BL")


def test_quad_entirely_outside_the_image_is_reported():
    outside = [[-300, 100], [-100, 100], [-100, 200], [-300, 200]]
    assert_one_problem(ground_truth_problems(entry(tv(quad=outside, truncated=["left"]))), "overlap")


# ---- ground truth: flags ---------------------------------------------------

def test_truncated_list_missing_a_side_is_reported():
    cut_off = [[-100, 100], [300, 100], [300, 200], [-100, 200]]
    assert_one_problem(ground_truth_problems(entry(tv(quad=cut_off, truncated=[]))), "truncated")


def test_truncated_list_naming_a_side_that_is_not_cut_off_is_reported():
    assert_one_problem(ground_truth_problems(entry(tv(truncated=["left"]))), "truncated")


def test_truncated_that_is_not_a_list_is_reported():
    assert_one_problem(ground_truth_problems(entry(tv(truncated="left"))), "truncated")


def test_occluded_that_is_not_a_boolean_is_reported():
    assert_one_problem(ground_truth_problems(entry(tv(occluded="yes"))), "occluded")


def test_missing_occluded_is_reported():
    without = {"quad": GOOD_QUAD, "truncated": [], "reflection": False}
    assert_one_problem(ground_truth_problems(entry(without)), "occluded")


def test_reflection_that_is_not_a_boolean_is_reported():
    assert_one_problem(ground_truth_problems(entry(tv(reflection=1))), "reflection")


# ---- ground truth: messages ------------------------------------------------

def test_problem_messages_name_the_image_and_the_tv():
    other = [[350, 250], [550, 250], [550, 350], [350, 350]]
    problems = ground_truth_problems(entry(tv(), tv(quad=other, occluded="yes")))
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


def test_well_formed_credit_has_no_problems():
    full = credit(author_url="https://x.example/a", source_url="http://x.example/p", license_url="https://x.example/l")
    assert problems_in_attribution({"a.jpg": full}, ["a.jpg"]) == []


def test_own_photo_with_only_required_fields_has_no_problems():
    own = {"author": "Me", "source": "own", "license": "CC0-1.0"}
    assert problems_in_attribution({"mine.jpg": own}, ["mine.jpg"]) == []


def test_missing_author_is_reported():
    without = {"source": "own", "license": "CC0-1.0"}
    assert_one_problem(problems_in_attribution({"a.jpg": without}, ["a.jpg"]), "author")


def test_empty_source_is_reported():
    assert_one_problem(problems_in_attribution({"a.jpg": credit(source="")}, ["a.jpg"]), "source")


def test_whitespace_only_license_is_reported():
    assert_one_problem(problems_in_attribution({"a.jpg": credit(license="  ")}, ["a.jpg"]), "license")


def test_non_string_author_is_reported():
    assert_one_problem(problems_in_attribution({"a.jpg": credit(author=None)}, ["a.jpg"]), "author")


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
