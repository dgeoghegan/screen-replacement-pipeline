import pytest

from screen_replacement.ingestion import discover_images


def touch(*paths):
    for path in paths:
        path.write_bytes(b"")


def test_returns_sorted_image_paths_and_ignores_other_files(tmp_path):
    touch(tmp_path / "b.jpg", tmp_path / "a.PNG", tmp_path / "c.jpeg", tmp_path / "notes.txt")
    assert [p.rsplit("/", 1)[-1] for p in discover_images(str(tmp_path))] == ["a.PNG", "b.jpg", "c.jpeg"]


def test_only_keeps_images_whose_filename_contains_the_text(tmp_path):
    touch(tmp_path / "alpha-1.jpg", tmp_path / "alpha-2.jpg", tmp_path / "beta.jpg")
    names = [p.rsplit("/", 1)[-1] for p in discover_images(str(tmp_path), only="alpha")]
    assert names == ["alpha-1.jpg", "alpha-2.jpg"]


def test_only_matches_the_filename_not_the_directory(tmp_path):
    folder = tmp_path / "alpha_folder"
    folder.mkdir()
    touch(folder / "beta.jpg")
    with pytest.raises(ValueError, match="matching"):
        discover_images(str(folder), only="alpha")


def test_only_with_no_match_says_what_it_looked_for(tmp_path):
    touch(tmp_path / "a.jpg")
    with pytest.raises(ValueError, match="matching 'zzz'"):
        discover_images(str(tmp_path), only="zzz")


def test_directory_without_images_is_an_error(tmp_path):
    touch(tmp_path / "notes.txt")
    with pytest.raises(ValueError, match="No images found"):
        discover_images(str(tmp_path))


def test_missing_directory_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="Not a directory"):
        discover_images(str(tmp_path / "missing"))
