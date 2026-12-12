from __future__ import annotations

import logging
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import httpx
from pydantic import BaseModel

from gaffer import fpl_client, snapshots, storage
from gaffer.config import RAW_DIR, REQUEST_DELAY, SNAPSHOTS_DIR
from gaffer.fpl_client import JSONArray, JSONObject

logger = logging.getLogger(__name__)


class Element(BaseModel, frozen=True, extra="ignore"):
    """The one field we read off each bootstrap-static element."""

    id: int


class BootstrapStaticData(BaseModel, frozen=True, extra="ignore"):
    """Top-level shape of bootstrap-static — envelope only.

    Validates that the keys we depend on exist and are lists of objects.
    Contents stay unmodelled (JSONArray) except `elements`, where we read `id`.
    We'll validate the rest of the shape in a later stage.
    """

    elements: list[Element]
    teams: JSONArray
    events: JSONArray
    element_types: JSONArray


class FetchReport(BaseModel, frozen=True, extra="forbid"):
    """
    Metadata on what we were (or weren't) able to fetch from the FPL API.
    """

    fetched_at: datetime
    n_ok: int
    failed_ids: list[int]


def fetch_live_fpl_data(
    client: httpx.Client,
    raw_dir: Path = RAW_DIR,
    snapshots_dir: Path = SNAPSHOTS_DIR,
    delay: float = REQUEST_DELAY,
    *,
    sleep: Callable[[float], None] = time.sleep,
) -> FetchReport:
    bootstrap_static = fpl_client.bootstrap_static(client, sleep=sleep)
    storage.save_raw("bootstrap", bootstrap_static, raw_dir)  # snapshot FIRST
    fixtures = fpl_client.fixtures(client, sleep=sleep)
    storage.save_raw("fixtures", fixtures, raw_dir)
    # Archived before validation, so a format FPL changed is still on record.
    snapshots.archive_snapshot(bootstrap_static, fixtures, fetched_at=datetime.now(UTC), snapshots_dir=snapshots_dir)

    bootstrap_static_validated = BootstrapStaticData.model_validate(bootstrap_static)

    element_ids = [e.id for e in bootstrap_static_validated.elements]
    summaries, failed = _fetch_summaries(client, element_ids, delay, sleep=sleep)
    storage.save_raw("element_summaries", summaries, raw_dir)  # one blob, keyed by id

    report = FetchReport(fetched_at=datetime.now(UTC), n_ok=len(summaries), failed_ids=failed)
    storage.save_raw("fetch_report", report.model_dump(mode="json"), raw_dir)
    return report


def _fetch_summaries(
    client: httpx.Client,
    element_ids: list[int],
    delay: float,
    *,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[dict[int, JSONObject], list[int]]:
    summaries: dict[int, JSONObject] = {}
    failed: list[int] = []
    for i, eid in enumerate(element_ids):
        try:
            summaries[eid] = fpl_client.element_summary(client, eid, sleep=sleep)
        except httpx.HTTPError as exc:
            logger.warning(f"element_summary {eid} unrecoverable: {exc}")
            failed.append(eid)
        if i < len(element_ids) - 1:
            sleep(delay)
    return summaries, failed


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logger.info("Starting FPL data fetch")
    with fpl_client.create_client() as client:
        report = fetch_live_fpl_data(client)
    logger.info(f"fetched {report.n_ok} ok, {len(report.failed_ids)} failed")
