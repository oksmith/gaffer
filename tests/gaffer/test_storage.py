from pathlib import Path

import pytest

from gaffer import storage
from gaffer.fpl_client import JSON


def test_round_trip_returns_equal_object(tmp_path: Path) -> None:
    obj: JSON = {"a": [1, 2, 3], "b": {"nested": True}, "c": None}
    storage.save_raw("thing", obj, tmp_path)
    assert storage.load_raw("thing", tmp_path) == obj


def test_load_missing_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        storage.load_raw("never_written", tmp_path)


def test_int_keys_come_back_as_strings(tmp_path: Path) -> None:
    # int keys are intentionally passed to mirror the FPL API
    storage.save_raw("summaries", {1: {"x": 1}, 2: {"x": 2}}, tmp_path)
    loaded = storage.load_raw("summaries", tmp_path)
    assert isinstance(loaded, dict)
    assert set(loaded) == {"1", "2"}  # NOTE: not {1, 2}
    assert all(isinstance(k, str) for k in loaded)


def test_write_is_atomic_on_failure(tmp_path: Path) -> None:
    """If serialisation stops/breaks mid-write, the previous good file survives."""

    # First, save a good version of the received data
    storage.save_raw("bootstrap", {"version": "good"}, tmp_path)

    # A fake dumps that blows up mid-write, passed in rather than patching json.dumps globally
    def boom(_obj: object) -> str:
        raise RuntimeError("serialisation failed mid-write")

    # Now attempt to save a bad version
    with pytest.raises(RuntimeError):
        storage.save_raw("bootstrap", {"version": "new-but-doomed"}, tmp_path, dumps=boom)

    # the real file is untouched — still the old, complete contents
    assert storage.load_raw("bootstrap", tmp_path) == {"version": "good"}


def test_save_file_writes_the_bytes_and_creates_missing_folders(tmp_path: Path) -> None:
    path = tmp_path / "2016-17" / "gws" / "merged_gw.csv"

    storage.save_file(path, b"name,goals\nSaka,1\n")

    assert path.read_bytes() == b"name,goals\nSaka,1\n"


def test_save_file_replaces_an_existing_file(tmp_path: Path) -> None:
    path = tmp_path / "teams.csv"
    storage.save_file(path, b"old")

    storage.save_file(path, b"new")

    assert path.read_bytes() == b"new"


def test_save_file_leaves_no_temporary_file_behind(tmp_path: Path) -> None:
    storage.save_file(tmp_path / "teams.csv", b"id,name\n")

    assert [p.name for p in tmp_path.iterdir()] == ["teams.csv"]
