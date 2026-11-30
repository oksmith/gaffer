from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping, Sequence

import httpx

from gaffer.config import BACKOFF_BASE, BACKOFF_CAP, BASE_URL, MAX_RETRIES, REQUEST_TIMEOUT, RETRY_AFTER_CAP, USER_AGENT

logger = logging.getLogger(__name__)

# We keep these types generic on purpose, as we do stricter validation later on (when transforming
# the raw data into DataFrames. This layer is simply for getting things from the FPL API and storing.
JSONObject = dict[str, object]
JSONArray = list[dict[str, object]]

# Note: type JSON includes dicts with int keys because player summaries pass those in to be saved,
# but later on json.dumps stringifies the keys on the way out.
# Mapping/Sequence (not dict/list) because they're covariant: callers pass in concretely-typed
# dicts and lists (JSONObject, JSONArray, dict[int, JSONObject], ...), and dict/list are invariant
# so only an exact type match would satisfy them.
type JSON = Mapping[str, object] | Mapping[int, object] | Sequence[object] | str | int | float | bool | None

# This type represents what json.loads can actually produce.
type ParsedJSON = dict[str, object] | list[object] | str | int | float | bool | None

# Retry policy (applied by `_get`, and so by every function below):
# - connection-level failures    -> exponential backoff, retried
# - HTTP 429 (rate limited)      -> honour Retry-After, retried
# - HTTP 5xx (transient server)  -> exponential backoff, retried
# - HTTP 4xx (client error)      -> raise an error


def create_client() -> httpx.Client:
    """Build the httpx.Client used to talk to the FPL API."""
    return httpx.Client(
        base_url=BASE_URL,
        timeout=REQUEST_TIMEOUT,
        headers={"User-Agent": USER_AGENT},
        follow_redirects=True,  # redirects should be followed and not raised
    )


def _backoff(attempt: int) -> float:
    """Exponential backoff in seconds for the given attempt."""
    return min(BACKOFF_BASE * 2 ** (attempt - 1), BACKOFF_CAP)


def _retry_after(response: httpx.Response, attempt: int) -> float:
    """Seconds to wait after getting rate limited."""
    raw = response.headers.get("Retry-After")
    if raw is not None:
        try:
            return min(float(raw), RETRY_AFTER_CAP)
        except ValueError:
            # Apparently Retry-After can also be an HTTP date... in this case let's
            # fall back to _backoff(...)
            pass
    return _backoff(attempt)


def _get(
    client: httpx.Client,
    path: str,
    params: Mapping[str, str | int] | None = None,
    *,
    sleep: Callable[[float], None] = time.sleep,
) -> object:
    """Do a GET request on `path` and return JSON. Transient failures are retried."""
    logger.info(f"GET {path}")
    for attempt in range(MAX_RETRIES + 1):
        is_last = attempt == MAX_RETRIES
        try:
            response = client.get(path, params=params)
            response.raise_for_status()

        # Any error at the connection layer e.g. never got back valid HTTP response at all.
        except httpx.TransportError as exc:
            if is_last:
                raise
            wait = _backoff(attempt + 1)
            logger.warning(f"GET {path} failed ({exc}); retrying in {wait:.1f}s")
            sleep(wait)

        # Got back HTTP response but it contains an HTTP status code indicating error
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            if is_last or (status != 429 and status < 500):
                raise
            wait = _retry_after(exc.response, attempt + 1) if status == 429 else _backoff(attempt + 1)
            logger.warning(f"GET {path} -> {status}; retrying in {wait:.1f}s")
            sleep(wait)
        else:
            return response.json()


# TODO(oksmith, 2026-11-30): I don't really like the name "bootstrap_static". It refers to an FPL
# endpoint that probably makes sense for them internally, but it doesn't make much sense to me.
def bootstrap_static(client: httpx.Client, *, sleep: Callable[[float], None] = time.sleep) -> JSONObject:
    """Contains a summary of players, teams, gameweeks, element types. Used to get element summaries."""
    result = _get(client, "bootstrap-static/", sleep=sleep)
    if not isinstance(result, dict):
        raise TypeError(f"expected a JSON object from bootstrap-static/, got {type(result).__name__}")
    return result


def element_summary(
    client: httpx.Client, element_id: int, *, sleep: Callable[[float], None] = time.sleep
) -> JSONObject:
    """Per-player details containing rich information e.g. past/current history and upcoming fixtures."""
    path = f"element-summary/{element_id}/"
    result = _get(client, path, sleep=sleep)
    if not isinstance(result, dict):
        raise TypeError(f"expected a JSON object from {path}, got {type(result).__name__}")
    return result


def fixtures(
    client: httpx.Client, event: int | None = None, *, sleep: Callable[[float], None] = time.sleep
) -> JSONArray:
    """All fixtures (or a single gameweek's when event is supplied)."""
    params = {"event": event} if event is not None else None
    result = _get(client, "fixtures/", params=params, sleep=sleep)
    if not isinstance(result, list):
        raise TypeError(f"expected a JSON array from fixtures/, got {type(result).__name__}")
    return result
