import re
from pathlib import Path

import pytest

import screen_replacement.prompts as prompts_package
from screen_replacement.prompts import load_prompt

PROMPT_DIR = Path(prompts_package.__file__).parent
PROMPT_NAMES = sorted(p.stem for p in PROMPT_DIR.glob("*.txt"))
PACKAGE_DIR = PROMPT_DIR.parent
# the prompts the code asks for, found by reading its source: load_prompt("name")
REQUESTED = sorted({name for source in PACKAGE_DIR.rglob("*.py")
                    for name in re.findall(r'load_prompt\("([^"]+)"\)', source.read_text())})


def test_prompts_exist():
    assert PROMPT_NAMES


@pytest.mark.parametrize("name", PROMPT_NAMES)
def test_prompt_loads_and_is_not_empty(name):
    assert load_prompt(name).strip()


def test_the_source_asks_for_some_prompts():
    assert REQUESTED  # otherwise the next test would check nothing


@pytest.mark.parametrize("name", REQUESTED)
def test_every_prompt_the_code_asks_for_exists(name):
    assert name in PROMPT_NAMES
