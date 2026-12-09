import pytest
from helpers import assert_no_external_resources


@pytest.mark.parametrize("markup, is_external", [
    pytest.param('<img src="https://cdn.example.com/a.png">', True, id="img with an https src"),
    pytest.param("<img src='http://cdn.example.com/a.png'>", True, id="img with an http src, single quotes"),
    pytest.param('<a href="//cdn.example.com/x">x</a>', True, id="protocol-relative href"),
    pytest.param('<link rel="stylesheet" href="style.css">', True, id="a link tag"),
    pytest.param("<style>@import 'other.css';</style>", True, id="a CSS import"),
    pytest.param('<style>body { background: url("https://x.example/bg.png"); }</style>', True, id="CSS url() to another host"),
    pytest.param('<script src="app.js"></script>', True, id="a script with a src"),
    pytest.param('<img src="crops/room/a.jpg"><a href="../index.html">All runs</a><a href="a/index.html">run</a>', False,
                 id="relative links"),
    pytest.param("<div>error: GET https://example.com/api failed with 503</div>", False, id="a URL written as text"),
    pytest.param("<script>document.title = 'x';</script>", False, id="inline script"),
    pytest.param("<style>body { color: red; }</style>", False, id="inline style"),
])
def test_only_resources_that_load_from_outside_are_caught(markup, is_external):
    if is_external:
        with pytest.raises(AssertionError, match="external resource"):
            assert_no_external_resources(markup)
    else:
        assert_no_external_resources(markup)
