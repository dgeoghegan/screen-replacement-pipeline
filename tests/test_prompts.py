from pathlib import Path

import pytest

import screen_replacement.prompts as prompts_package
from screen_replacement.prompts import load_prompt

PROMPT_NAMES = sorted(p.stem for p in Path(prompts_package.__file__).parent.glob("*.txt"))


def test_prompts_exist():
    assert PROMPT_NAMES


@pytest.mark.parametrize("name", PROMPT_NAMES)
def test_prompt_loads_and_is_not_empty(name):
    assert load_prompt(name).strip()


@pytest.mark.parametrize("name", ["id_tv_1", "id_tv_2", "confirm_tv", "classify_crop", "evaluate_result"])
def test_prompts_the_pipeline_asks_for_exist(name):
    assert name in PROMPT_NAMES
