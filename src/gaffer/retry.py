import logging
from collections.abc import Callable, Mapping

import httpx

from gaffer.config import BACKOFF_BASE, BACKOFF_CAP, MAX_RETRIES, RETRY_AFTER_CAP

logger = logging.getLogger(__name__)

# Retry policy (applied by `get_with_retries`):
# - connection-level failures    -> exponential backoff, retried
# - HTTP 429 (rate limited)      -> honour Retry-After, retried
# - HTTP 5xx (transient server)  -> exponential backoff, retried
# - HTTP 4xx (client error)      -> raise an error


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


def get_with_retries(
    client: httpx.Client,
    path: str,
    params: Mapping[str, str | int] | None = None,
    *,
    sleep: Callable[[float], None],
) -> httpx.Response:
    """Do a GET request on `path` and return the response. Transient failures are retried."""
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
            return response
    raise RuntimeError("unreachable: the last attempt either returns or raises")
