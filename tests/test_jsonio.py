from screen_replacement.jsonio import write_json


def test_write_json_writes_sorted_indented_json_with_a_trailing_newline_and_creates_the_folder(tmp_path):
    path = tmp_path / "new" / "out.json"
    assert write_json(path, {"b": 1, "a": {"d": 2, "c": [3]}}) == path
    assert path.read_text() == '{\n  "a": {\n    "c": [\n      3\n    ],\n    "d": 2\n  },\n  "b": 1\n}\n'
