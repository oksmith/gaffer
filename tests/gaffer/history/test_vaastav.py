from pathlib import Path

import httpx
import pytest

from gaffer import storage
from gaffer.history import vaastav

_BASE_URL = "https://raw.example.test/data/"


def _client(files: dict[str, bytes], requested: list[str], failures: dict[str, int] | None = None) -> httpx.Client:
    """A fake vaastav server serving `files` by path, recording every path asked for in `requested`.

    `failures` maps a path to how many 503s it returns before serving the file.
    """
    remaining_failures = dict(failures or {})

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path.removeprefix("/data/")
        requested.append(path)
        if remaining_failures.get(path, 0) > 0:
            remaining_failures[path] -= 1
            return httpx.Response(503)
        if path not in files:
            return httpx.Response(404)
        return httpx.Response(200, content=files[path])

    return httpx.Client(base_url=_BASE_URL, transport=httpx.MockTransport(handler))


def _season_files(season: str) -> dict[str, bytes]:
    return {
        f"{season}/gws/merged_gw.csv": f"{season} gameweeks".encode(),
        f"{season}/players_raw.csv": f"{season} players".encode(),
        f"{season}/teams.csv": f"{season} teams".encode(),
        f"{season}/fixtures.csv": f"{season} fixtures".encode(),
    }


_TEAM_LIST = {"master_team_list.csv": b"season,team,team_name\n"}


def _no_sleep(_seconds: float) -> None:
    return None


def _fetch(client: httpx.Client, history_dir: Path, seasons: tuple[str, ...]) -> vaastav.HistoryDownload:
    return vaastav.fetch_fpl_history(client, history_dir, seasons=seasons, sleep=_no_sleep)


def test_fetch_downloads_a_seasons_files_keeping_vaastavs_layout(tmp_path: Path) -> None:
    files = _season_files("2024-25") | _TEAM_LIST
    _fetch(_client(files, []), tmp_path, ("2024-25",))

    for path, content in files.items():
        assert (tmp_path / path).read_bytes() == content


def test_fetch_skips_files_already_on_disk(tmp_path: Path) -> None:
    files = _season_files("2024-25") | _TEAM_LIST
    storage.save_file(tmp_path / "2024-25" / "players_raw.csv", b"already here")
    requested: list[str] = []

    download = _fetch(_client(files, requested), tmp_path, ("2024-25",))

    assert "2024-25/players_raw.csv" not in requested
    assert (tmp_path / "2024-25" / "players_raw.csv").read_bytes() == b"already here"
    assert download.skipped == ["2024-25/players_raw.csv"]


def test_fetch_reports_what_it_downloaded(tmp_path: Path) -> None:
    download = _fetch(_client(_season_files("2024-25") | _TEAM_LIST, []), tmp_path, ("2024-25",))

    assert sorted(download.downloaded) == sorted([*_season_files("2024-25"), "master_team_list.csv"])


def test_fetch_does_not_ask_for_files_vaastav_never_published(tmp_path: Path) -> None:
    files = {
        "2016-17/gws/merged_gw.csv": b"gameweeks",
        "2016-17/players_raw.csv": b"players",
    } | _TEAM_LIST
    requested: list[str] = []

    _fetch(_client(files, requested), tmp_path, ("2016-17",))

    assert "2016-17/teams.csv" not in requested
    assert "2016-17/fixtures.csv" not in requested


def test_fetch_downloads_the_shared_team_list_once_for_all_seasons(tmp_path: Path) -> None:
    files = _season_files("2023-24") | _season_files("2024-25") | _TEAM_LIST
    requested: list[str] = []

    _fetch(_client(files, requested), tmp_path, ("2023-24", "2024-25"))

    assert requested.count("master_team_list.csv") == 1


def test_fetch_names_the_season_and_file_when_a_download_fails(tmp_path: Path) -> None:
    files = _season_files("2024-25") | _TEAM_LIST
    del files["2024-25/teams.csv"]

    with pytest.raises(RuntimeError, match="could not download 2024-25/teams.csv"):
        _fetch(_client(files, []), tmp_path, ("2024-25",))


def test_fetch_retries_a_server_error_then_saves_the_file(tmp_path: Path) -> None:
    files = _season_files("2024-25") | _TEAM_LIST
    client = _client(files, [], failures={"2024-25/teams.csv": 1})

    _fetch(client, tmp_path, ("2024-25",))

    assert (tmp_path / "2024-25" / "teams.csv").read_bytes() == b"2024-25 teams"


def test_fetch_records_the_commit_it_downloaded_from(tmp_path: Path) -> None:
    _fetch(_client(_season_files("2024-25") | _TEAM_LIST, []), tmp_path, ("2024-25",))

    assert storage.load_raw("source", tmp_path) == {
        "repository": vaastav.VAASTAV_REPOSITORY,
        "commit": vaastav.VAASTAV_COMMIT,
    }


def test_fetch_refuses_to_mix_files_from_a_different_commit(tmp_path: Path) -> None:
    storage.save_raw("source", {"repository": vaastav.VAASTAV_REPOSITORY, "commit": "0" * 40}, tmp_path)
    requested: list[str] = []

    with pytest.raises(ValueError, match=f"pinned to {vaastav.VAASTAV_COMMIT}"):
        _fetch(_client(_season_files("2024-25") | _TEAM_LIST, requested), tmp_path, ("2024-25",))

    assert requested == []


def test_fetch_rejects_a_season_it_does_not_know(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown season '2015-16'"):
        _fetch(_client(_TEAM_LIST, []), tmp_path, ("2015-16",))


def test_client_downloads_from_the_pinned_commit() -> None:
    with vaastav.create_client() as client:
        assert str(client.base_url) == (
            f"https://raw.githubusercontent.com/{vaastav.VAASTAV_REPOSITORY}/{vaastav.VAASTAV_COMMIT}/data/"
        )
