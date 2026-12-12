import gzip
import json
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest

from gaffer import snapshots
from gaffer.config import BASE_URL

_FETCHED_AT = datetime(2026, 12, 7, 4, 19, 27, 216902, tzinfo=UTC)
_BOOTSTRAP = {"events": [{"id": 1, "deadline_time": "2026-08-21T17:30:00Z"}], "elements": []}
_FIXTURES = [{"id": 1, "event": 1, "team_h": 1, "team_a": 2}]


def _read(path: Path) -> object:
    return json.loads(gzip.decompress(path.read_bytes()))


def test_a_snapshot_is_filed_under_its_fetch_time(tmp_path: Path) -> None:
    folder = snapshots.archive_snapshot(_BOOTSTRAP, _FIXTURES, fetched_at=_FETCHED_AT, snapshots_dir=tmp_path)

    assert folder == tmp_path / "2026-12-07T041927Z"
    assert sorted(path.name for path in folder.iterdir()) == ["bootstrap.json.gz", "fixtures.json.gz"]


def test_the_archived_files_hold_exactly_what_was_fetched(tmp_path: Path) -> None:
    folder = snapshots.archive_snapshot(_BOOTSTRAP, _FIXTURES, fetched_at=_FETCHED_AT, snapshots_dir=tmp_path)

    assert _read(folder / "bootstrap.json.gz") == _BOOTSTRAP
    assert _read(folder / "fixtures.json.gz") == _FIXTURES


def test_any_shape_of_data_is_archived(tmp_path: Path) -> None:
    folder = snapshots.archive_snapshot(
        {"not": "a bootstrap"}, "nor fixtures", fetched_at=_FETCHED_AT, snapshots_dir=tmp_path
    )

    assert _read(folder / "fixtures.json.gz") == "nor fixtures"


def test_a_snapshot_is_never_overwritten(tmp_path: Path) -> None:
    snapshots.archive_snapshot(_BOOTSTRAP, _FIXTURES, fetched_at=_FETCHED_AT, snapshots_dir=tmp_path)

    with pytest.raises(FileExistsError, match="2026-12-07T041927Z already exists"):
        snapshots.archive_snapshot({}, [], fetched_at=_FETCHED_AT, snapshots_dir=tmp_path)

    assert _read(tmp_path / "2026-12-07T041927Z" / "bootstrap.json.gz") == _BOOTSTRAP


def test_only_finished_snapshots_are_left_behind(tmp_path: Path) -> None:
    snapshots.archive_snapshot(_BOOTSTRAP, _FIXTURES, fetched_at=_FETCHED_AT, snapshots_dir=tmp_path)

    assert [path.name for path in tmp_path.iterdir()] == ["2026-12-07T041927Z"]


def test_a_fetch_time_without_a_timezone_raises(tmp_path: Path) -> None:
    naive = datetime(2026, 12, 7, 4, 19, 27)  # noqa: DTZ001  # the missing timezone is under test

    with pytest.raises(ValueError, match="must be in UTC"):
        snapshots.archive_snapshot(_BOOTSTRAP, _FIXTURES, fetched_at=naive, snapshots_dir=tmp_path)


def test_a_fetch_time_in_another_timezone_raises(tmp_path: Path) -> None:
    bangkok = _FETCHED_AT.astimezone(timezone(timedelta(hours=7)))

    with pytest.raises(ValueError, match="must be in UTC"):
        snapshots.archive_snapshot(_BOOTSTRAP, _FIXTURES, fetched_at=bangkok, snapshots_dir=tmp_path)


def test_take_snapshot_fetches_and_archives_only_the_bootstrap_and_fixtures(tmp_path: Path) -> None:
    requested: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested.append(request.url.path)
        if "bootstrap-static" in request.url.path:
            return httpx.Response(200, json=_BOOTSTRAP)
        if "fixtures" in request.url.path:
            return httpx.Response(200, json=_FIXTURES)
        return httpx.Response(404)

    client = httpx.Client(base_url=BASE_URL, transport=httpx.MockTransport(handler))
    folder = snapshots.take_snapshot(client, tmp_path, sleep=lambda _s: None)

    assert len(requested) == 2
    assert _read(folder / "bootstrap.json.gz") == _BOOTSTRAP
    assert _read(folder / "fixtures.json.gz") == _FIXTURES
