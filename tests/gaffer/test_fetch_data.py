import gzip
import json
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from gaffer import fetch_data, storage
from gaffer.config import BASE_URL

# Setup


def _mock_fpl_client(
    bootstrap: dict,
    fixtures: list | None = None,
    fail_ids: frozenset[int] = frozenset(),
    calls: list[str] | None = None,
) -> httpx.Client:
    """An httpx.Client wired to a fake FPL server: returns `bootstrap`/`fixtures`, and
    per-id summaries, failing for any id in `fail_ids`. Records every request path hit
    into `calls` (passed in by the test, so it can inspect what was asked for)."""
    fixtures = fixtures if fixtures is not None else []
    calls = calls if calls is not None else []

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        calls.append(path)
        if "bootstrap-static" in path:
            return httpx.Response(200, json=bootstrap)
        if "fixtures" in path:
            return httpx.Response(200, json=fixtures)
        if "element-summary" in path:
            element_id = int(path.rstrip("/").rsplit("/", 1)[-1])
            if element_id in fail_ids:
                return httpx.Response(500)  # never recovers; _get exhausts its retries
            return httpx.Response(200, json={"history": [], "history_past": [], "fixtures": []})
        raise AssertionError(f"unexpected request path: {path}")

    return httpx.Client(base_url=BASE_URL, transport=httpx.MockTransport(handler))


def _element_summary_ids(calls: list[str]) -> list[int]:
    """The element ids `/element-summary/{id}/` was requested for, in order, collapsing
    each id's retries into a single entry."""
    ids = [int(path.rstrip("/").rsplit("/", 1)[-1]) for path in calls if "element-summary" in path]
    deduped: list[int] = []
    for i in ids:
        if not deduped or deduped[-1] != i:
            deduped.append(i)
    return deduped


def _valid_bootstrap(ids: list[int]) -> dict:
    return {
        "elements": [{"id": i, "web_name": f"p{i}", "team": 1, "element_type": 3} for i in ids],
        "teams": [{"id": 1, "name": "Team"}],
        "events": [{"id": 1}],
        "element_types": [{"id": 3, "singular_name": "Midfielder"}],
    }


# Start of actual tests


def test_partial_failure_collects_rest_and_records_failed(tmp_path: Path) -> None:
    calls: list[str] = []
    client = _mock_fpl_client(_valid_bootstrap([1, 2, 3]), fail_ids=frozenset({2}), calls=calls)

    report = fetch_data.fetch_live_fpl_data(
        client, raw_dir=tmp_path, snapshots_dir=tmp_path / "snapshots", delay=0.0, sleep=lambda _s: None
    )

    # Check what we expect for a partial failure
    assert report.n_ok == 2
    assert report.failed_ids == [2]
    assert _element_summary_ids(calls) == [1, 2, 3]  # check that the loop continued past the failure
    saved = storage.load_raw("element_summaries", tmp_path)
    assert isinstance(saved, dict)
    assert set(saved) == {"1", "3"}  # check that only successes persisted (str keys)


def test_save_raw_before_validate_and_aborts_on_drift(tmp_path: Path) -> None:
    bad_bootstrap = {"teams": [], "events": [], "element_types": []}  # 'elements' missing
    calls: list[str] = []
    client = _mock_fpl_client(bad_bootstrap, calls=calls)

    with pytest.raises(ValidationError):
        fetch_data.fetch_live_fpl_data(
            client, raw_dir=tmp_path, snapshots_dir=tmp_path / "snapshots", delay=0.0, sleep=lambda _s: None
        )

    # snapshot was written BEFORE validation blew up i.e. we can inspect what broke
    assert storage.load_raw("bootstrap", tmp_path) == bad_bootstrap

    # validation aborted before the element-summary loop i.e. no wasted API calls
    assert not any("element-summary" in path for path in calls)


def test_envelope_drift_wrong_type_is_caught(tmp_path: Path) -> None:
    # 'elements' is present but the wrong shape (dict, not a list of objects)
    bad_bootstrap = {"elements": {"nope": 1}, "teams": [], "events": [], "element_types": []}
    client = _mock_fpl_client(bad_bootstrap)

    with pytest.raises(ValidationError):
        fetch_data.fetch_live_fpl_data(
            client, raw_dir=tmp_path, snapshots_dir=tmp_path / "snapshots", delay=0.0, sleep=lambda _s: None
        )


def test_element_missing_id_is_caught(tmp_path: Path) -> None:
    # an element is present but missing the one field we read off it
    bad_bootstrap = {
        "elements": [{"web_name": "p1", "team": 1, "element_type": 3}],
        "teams": [{"id": 1, "name": "Team"}],
        "events": [{"id": 1}],
        "element_types": [{"id": 3, "singular_name": "Midfielder"}],
    }
    client = _mock_fpl_client(bad_bootstrap)

    with pytest.raises(ValidationError):
        fetch_data.fetch_live_fpl_data(
            client, raw_dir=tmp_path, snapshots_dir=tmp_path / "snapshots", delay=0.0, sleep=lambda _s: None
        )


def test_report_is_accurate_on_clean_run(tmp_path: Path) -> None:
    client = _mock_fpl_client(_valid_bootstrap([10, 20, 30, 40]))

    report = fetch_data.fetch_live_fpl_data(
        client, raw_dir=tmp_path, snapshots_dir=tmp_path / "snapshots", delay=0.0, sleep=lambda _s: None
    )

    assert report.n_ok == 4
    assert report.failed_ids == []
    assert report.fetched_at.tzinfo is not None

    # check that report was persisted
    raw = storage.load_raw("fetch_report", tmp_path)
    assert isinstance(raw, dict)
    assert raw["n_ok"] == 4


def test_fetch_archives_the_bootstrap_and_fixtures(tmp_path: Path) -> None:
    bootstrap = _valid_bootstrap([1])
    client = _mock_fpl_client(bootstrap, fixtures=[{"id": 9}])

    fetch_data.fetch_live_fpl_data(
        client, raw_dir=tmp_path, snapshots_dir=tmp_path / "snapshots", delay=0.0, sleep=lambda _s: None
    )

    [snapshot] = (tmp_path / "snapshots").iterdir()
    assert json.loads(gzip.decompress((snapshot / "bootstrap.json.gz").read_bytes())) == bootstrap
    assert json.loads(gzip.decompress((snapshot / "fixtures.json.gz").read_bytes())) == [{"id": 9}]


def test_a_bootstrap_that_fails_validation_is_still_archived(tmp_path: Path) -> None:
    client = _mock_fpl_client({"elements": "not a list"})

    with pytest.raises(ValidationError):
        fetch_data.fetch_live_fpl_data(
            client, raw_dir=tmp_path, snapshots_dir=tmp_path / "snapshots", delay=0.0, sleep=lambda _s: None
        )

    [snapshot] = (tmp_path / "snapshots").iterdir()
    assert json.loads(gzip.decompress((snapshot / "bootstrap.json.gz").read_bytes())) == {"elements": "not a list"}
