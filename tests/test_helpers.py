import pytest
from helpers import assert_no_external_resources


@pytest.mark.parametrize("markup", [
    '<img src="https://cdn.example.com/a.png">',
    "<img src='http://cdn.example.com/a.png'>",
    '<a href="//cdn.example.com/x">x</a>',
    '<link rel="stylesheet" href="style.css">',
    "<style>@import 'other.css';</style>",
    '<style>body { background: url("https://x.example/bg.png"); }</style>',
    '<script src="app.js"></script>',
])
def test_external_resources_are_caught(markup):
    with pytest.raises(AssertionError, match="external resource"):
        assert_no_external_resources(markup)


@pytest.mark.parametrize("markup", [
    '<img src="crops/room/a.jpg"><a href="../index.html">All runs</a><a href="a/index.html">run</a>',
    "<div>error: GET https://example.com/api failed with 503</div>",
    "<script>document.title = 'x';</script>",
    "<style>body { color: red; }</style>",
])
def test_relative_links_inline_code_and_urls_written_as_text_are_fine(markup):
    assert_no_external_resources(markup)
