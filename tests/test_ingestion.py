import pytest

from screen_replacement.ingestion import discover_images


def touch(*paths):
    for path in paths:
        path.write_bytes(b"")


def test_returns_sorted_image_paths_and_ignores_other_files(tmp_path):
    touch(tmp_path / "b.jpg", tmp_path / "a.PNG", tmp_path / "c.jpeg", tmp_path / "notes.txt")
    assert [p.rsplit("/", 1)[-1] for p in discover_images(str(tmp_path))] == ["a.PNG", "b.jpg", "c.jpeg"]


def test_only_keeps_images_whose_filename_not_directory_contains_the_text(tmp_path):
    folder = tmp_path / "alpha_folder"  # its own name matches, which must not count
    folder.mkdir()
    touch(folder / "alpha-1.jpg", folder / "alpha-2.jpg", folder / "beta.jpg")
    names = [p.rsplit("/", 1)[-1] for p in discover_images(str(folder), only="alpha")]
    assert names == ["alpha-1.jpg", "alpha-2.jpg"]


@pytest.mark.parametrize("make_input, message", [
    pytest.param(lambda path: (touch(path / "notes.txt"), str(path))[1], "No images found", id="a directory without images"),
    pytest.param(lambda path: str(path / "missing"), "Not a directory", id="a missing directory"),
])
def test_input_that_cannot_give_images_is_an_error(tmp_path, make_input, message):
    with pytest.raises(ValueError, match=message):
        discover_images(make_input(tmp_path))
