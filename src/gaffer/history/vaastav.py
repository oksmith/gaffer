"""Downloads vaastav's historical FPL data, pinned to one upstream commit."""

import logging
import time
from collections.abc import Callable
from pathlib import Path
from urllib.parse import quote

import httpx
from pydantic import BaseModel

from gaffer import storage
from gaffer.config import FPL_HISTORY_DIR, REQUEST_TIMEOUT, UNDERSTAT_VAASTAV_DIR, USER_AGENT
from gaffer.retry import get_with_retries

logger = logging.getLogger(__name__)

VAASTAV_REPOSITORY = "vaastav/Fantasy-Premier-League"
# Bump this to take newer upstream data.
VAASTAV_COMMIT = "7ca01d3821a68ced454cd1f2195be40ed697629b"
_RAW_URL = "https://raw.githubusercontent.com/{repository}/{commit}/data/"

SEASONS = (
    "2016-17",
    "2017-18",
    "2018-19",
    "2019-20",
    "2020-21",
    "2021-22",
    "2022-23",
    "2023-24",
    "2024-25",
    "2025-26",
    "2026-27",
)
_SEASON_FILES = ("gws/merged_gw.csv", "players_raw.csv", "teams.csv", "fixtures.csv")
# vaastav never published these for some reason, but master_team_list.csv has the early
# seasons' team names, so we use that to fill in the gaps.
_UNPUBLISHED = frozenset(
    {
        ("2016-17", "teams.csv"),
        ("2016-17", "fixtures.csv"),
        ("2017-18", "teams.csv"),
        ("2017-18", "fixtures.csv"),
        ("2018-19", "teams.csv"),
    }
)
_SHARED_FILES = ("master_team_list.csv",)
_SOURCE_NAME = "source"

# vaastav's Understat folders hold one file per player (`{Name}_{understat_id}.csv`, the player's
# whole Understat career) only for these seasons. Earlier folders hold team files and season totals.
UNDERSTAT_SEASONS = ("2021-22", "2022-23", "2023-24", "2024-25")
# Team files and season totals sit beside the player files; their names start with this.
_UNDERSTAT_NON_PLAYER_PREFIX = "understat_"
_TREE_URL = "https://api.github.com/repos/{repository}/git/trees/{commit}:data/{season}/understat"
# A polite gap between the ~2,900 file downloads.
_UNDERSTAT_DOWNLOAD_DELAY = 0.1  # seconds


class VaastavSource(BaseModel, frozen=True, extra="forbid"):
    """Where a history folder's files were downloaded from."""

    repository: str
    commit: str


class _TreeEntry(BaseModel, frozen=True, extra="ignore"):
    path: str
    type: str


class _Tree(BaseModel, frozen=True, extra="ignore"):
    """A folder listing from GitHub's git trees API."""

    tree: list[_TreeEntry]
    truncated: bool


class HistoryDownload(BaseModel, frozen=True, extra="forbid"):
    """The files a fetch downloaded, and those it skipped because they were already on disk."""

    downloaded: list[str]
    skipped: list[str]


def check_seasons(seasons: tuple[str, ...]) -> None:
    """Raise ValueError if `seasons` is empty or names a season not in SEASONS."""
    if not seasons:
        raise ValueError("no seasons given")
    for season in seasons:
        if season not in SEASONS:
            raise ValueError(f"unknown season {season!r}; expected one of {', '.join(SEASONS)}")


def create_client() -> httpx.Client:
    """Build the httpx.Client that downloads from vaastav's repository at the pinned commit."""
    return httpx.Client(
        base_url=_RAW_URL.format(repository=VAASTAV_REPOSITORY, commit=VAASTAV_COMMIT),
        timeout=REQUEST_TIMEOUT,
        headers={"User-Agent": USER_AGENT},
        follow_redirects=True,
    )


def fetch_fpl_history(
    client: httpx.Client,
    history_dir: Path = FPL_HISTORY_DIR,
    seasons: tuple[str, ...] = SEASONS,
    *,
    sleep: Callable[[float], None] = time.sleep,
) -> HistoryDownload:
    """Download each season's files into `history_dir`, keeping vaastav's layout and skipping files already there."""
    for season in seasons:
        if season not in SEASONS:
            raise ValueError(f"unknown season {season!r}; expected one of {', '.join(SEASONS)}")
    _record_source(history_dir)

    paths = list(_SHARED_FILES)
    for season in seasons:
        paths.extend(f"{season}/{file}" for file in _SEASON_FILES if (season, file) not in _UNPUBLISHED)

    downloaded: list[str] = []
    skipped: list[str] = []
    for path in paths:
        destination = history_dir / path
        if destination.exists():
            skipped.append(path)
            continue
        try:
            response = get_with_retries(client, path, sleep=sleep)
        except httpx.HTTPError as exc:
            raise RuntimeError(
                f"could not download {path} from {VAASTAV_REPOSITORY} at {VAASTAV_COMMIT}: {exc}"
            ) from exc
        storage.save_file(destination, response.content)
        downloaded.append(path)
    return HistoryDownload(downloaded=downloaded, skipped=skipped)


def fetch_understat_history(
    client: httpx.Client,
    understat_dir: Path = UNDERSTAT_VAASTAV_DIR,
    seasons: tuple[str, ...] = UNDERSTAT_SEASONS,
    *,
    sleep: Callable[[float], None] = time.sleep,
) -> HistoryDownload:
    """Download each season's Understat player files into `understat_dir/{season}/`, skipping files already there.

    Each season's folder is listed through GitHub's API at the pinned commit. Team files and
    season totals are left out.
    """
    for season in seasons:
        if season not in UNDERSTAT_SEASONS:
            raise ValueError(
                f"vaastav has no Understat player files for {season!r}; expected one of {', '.join(UNDERSTAT_SEASONS)}"
            )
    _record_source(understat_dir)

    downloaded: list[str] = []
    skipped: list[str] = []
    for season in seasons:
        for name in _understat_player_files(client, season, sleep=sleep):
            path = f"{season}/{name}"
            destination = understat_dir / season / name
            if destination.exists():
                skipped.append(path)
                continue
            sleep(_UNDERSTAT_DOWNLOAD_DELAY)
            # Some names hold characters with a meaning in URLs, such as the # of "O&#039;Shea".
            remote = f"{season}/understat/{quote(name)}"
            try:
                response = get_with_retries(client, remote, sleep=sleep)
            except httpx.HTTPError as exc:
                raise RuntimeError(
                    f"could not download {remote} from {VAASTAV_REPOSITORY} at {VAASTAV_COMMIT}: {exc}"
                ) from exc
            storage.save_file(destination, response.content)
            downloaded.append(path)
    return HistoryDownload(downloaded=downloaded, skipped=skipped)


def _understat_player_files(client: httpx.Client, season: str, *, sleep: Callable[[float], None]) -> list[str]:
    """The names of the player files in `season`'s Understat folder at the pinned commit."""
    url = _TREE_URL.format(repository=VAASTAV_REPOSITORY, commit=VAASTAV_COMMIT, season=season)
    try:
        listing = _Tree.model_validate(get_with_retries(client, url, sleep=sleep).json())
    except httpx.HTTPError as exc:
        raise RuntimeError(f"could not list {season}'s Understat folder at {VAASTAV_COMMIT}: {exc}") from exc
    if listing.truncated:
        raise RuntimeError(f"GitHub's listing of {season}'s Understat folder was truncated")
    return sorted(
        entry.path
        for entry in listing.tree
        if entry.type == "blob" and not entry.path.startswith(_UNDERSTAT_NON_PLAYER_PREFIX)
    )


def _record_source(history_dir: Path) -> None:
    pinned = VaastavSource(repository=VAASTAV_REPOSITORY, commit=VAASTAV_COMMIT)
    if not (history_dir / f"{_SOURCE_NAME}.json").exists():
        storage.save_raw(_SOURCE_NAME, pinned.model_dump(), history_dir)
        return
    recorded = VaastavSource.model_validate(storage.load_raw(_SOURCE_NAME, history_dir))
    if recorded != pinned:
        raise ValueError(
            f"{history_dir} holds files from {recorded.repository} at {recorded.commit}, but gaffer is pinned to "
            f"{VAASTAV_COMMIT}; delete the folder to download the pinned commit"
        )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    with create_client() as client:
        download = fetch_fpl_history(client)
    logger.info(f"downloaded {len(download.downloaded)} files, skipped {len(download.skipped)} already on disk")


def understat_main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    with create_client() as client:
        download = fetch_understat_history(client)
    logger.info(f"downloaded {len(download.downloaded)} files, skipped {len(download.skipped)} already on disk")
