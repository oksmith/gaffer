"""Archives what FPL published at a moment in time: the bootstrap and fixtures, as fetched.

`fetch-data` overwrites `data/raw/` on every run, but a snapshot taken before a deadline is
the only record of what was known then (the schedule, injury news, chance of playing, prices).
Snapshots are filed under their fetch time and never overwritten.
"""

import gzip
import json
import logging
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx

from gaffer import fpl_client, storage
from gaffer.config import SNAPSHOTS_DIR

logger = logging.getLogger(__name__)


def archive_snapshot(bootstrap: object, fixtures: object, *, fetched_at: datetime, snapshots_dir: Path) -> Path:
    """Save gzipped copies of `bootstrap` and `fixtures` under `snapshots_dir/{fetched_at}/`.

    Nothing is parsed, so the archive keeps whatever FPL sent, even in a format we don't expect.
    """
    if fetched_at.utcoffset() != timedelta(0):
        raise ValueError(f"fetched_at must be in UTC, got {fetched_at.isoformat()}")
    folder = snapshots_dir / fetched_at.strftime("%Y-%m-%dT%H%M%SZ")
    if folder.exists():
        raise FileExistsError(f"snapshot {folder.name} already exists")

    # Both files go into a hidden folder that's renamed into place, so an interrupted run never
    # leaves half a snapshot behind.
    unfinished = snapshots_dir / f".{folder.name}.unfinished"
    for name, data in {"bootstrap": bootstrap, "fixtures": fixtures}.items():
        storage.save_file(unfinished / f"{name}.json.gz", gzip.compress(json.dumps(data).encode("utf-8")))
    unfinished.rename(folder)
    return folder


def take_snapshot(
    client: httpx.Client, snapshots_dir: Path = SNAPSHOTS_DIR, *, sleep: Callable[[float], None] = time.sleep
) -> Path:
    """Fetch the bootstrap and fixtures, and archive them."""
    bootstrap = fpl_client.bootstrap_static(client, sleep=sleep)
    fixtures = fpl_client.fixtures(client, sleep=sleep)
    return archive_snapshot(bootstrap, fixtures, fetched_at=datetime.now(UTC), snapshots_dir=snapshots_dir)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    with fpl_client.create_client() as client:
        folder = take_snapshot(client)
    logger.info(f"archived snapshot {folder}")
