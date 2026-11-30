import httpx
import pytest

from gaffer import fpl_client
from gaffer.config import BASE_URL, MAX_RETRIES


def _client(handler) -> httpx.Client:
    return httpx.Client(base_url=BASE_URL, transport=httpx.MockTransport(handler))


def test_429_honours_retry_after_then_succeeds() -> None:
    calls = {"n": 0}

    # Mock out a single 429 response followed by success
    def handler(_request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, headers={"Retry-After": "3"}, json={})
        return httpx.Response(200, json={"ok": True})

    result = fpl_client.bootstrap_static(_client(handler), sleep=lambda _s: None)
    assert result == {"ok": True}
    assert calls["n"] == 2  # one 429, one success


def test_5xx_backs_off_then_succeeds() -> None:
    calls = {"n": 0}

    # Mock out a single backoff followed by success (i.e retrying works)
    def handler(_request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(500)
        return httpx.Response(200, json={"ok": True})

    result = fpl_client.bootstrap_static(_client(handler), sleep=lambda _s: None)
    assert result == {"ok": True}
    assert calls["n"] == 2


def test_404_raises_immediately_zero_retries() -> None:
    calls = {"n": 0}

    # Mock out situation with a client error 404
    def handler(_request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(404)

    with pytest.raises(httpx.HTTPStatusError):
        fpl_client.bootstrap_static(_client(handler), sleep=lambda _s: None)

    assert calls["n"] == 1  # no retry on a client error


def test_retries_exhaust_then_last_error_propagates() -> None:
    calls = {"n": 0}

    # Mock out situation where we're always getting 500 responses
    def handler(_request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(500)  # never recovers

    with pytest.raises(httpx.HTTPStatusError):
        fpl_client.bootstrap_static(_client(handler), sleep=lambda _s: None)

    assert calls["n"] == MAX_RETRIES + 1  # initial try + MAX_RETRIES retries
