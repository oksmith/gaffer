import httpx
import pytest

from gaffer import retry
from gaffer.config import MAX_RETRIES

_BASE_URL = "https://example.test/"


def _client(handler) -> httpx.Client:
    return httpx.Client(base_url=_BASE_URL, transport=httpx.MockTransport(handler))


def _no_sleep(_seconds: float) -> None:
    return None


def test_get_with_retries_returns_the_response_with_its_body_unparsed() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"name,goals\nSaka,1\n")

    response = retry.get_with_retries(_client(handler), "file.csv", sleep=_no_sleep)

    assert response.content == b"name,goals\nSaka,1\n"


def test_get_with_retries_retries_a_connection_error_then_succeeds() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            raise httpx.ConnectError("connection refused", request=request)
        return httpx.Response(200, content=b"ok")

    response = retry.get_with_retries(_client(handler), "file.csv", sleep=_no_sleep)

    assert response.content == b"ok"
    assert calls["n"] == 2


def test_get_with_retries_waits_as_long_as_retry_after_says_on_a_429() -> None:
    waits: list[float] = []
    calls = {"n": 0}

    def handler(_request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, headers={"Retry-After": "3"})
        return httpx.Response(200, content=b"ok")

    retry.get_with_retries(_client(handler), "file.csv", sleep=waits.append)

    assert waits == [3.0]


def test_get_with_retries_raises_a_client_error_without_retrying() -> None:
    calls = {"n": 0}

    def handler(_request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(404)

    with pytest.raises(httpx.HTTPStatusError):
        retry.get_with_retries(_client(handler), "missing.csv", sleep=_no_sleep)

    assert calls["n"] == 1


def test_get_with_retries_gives_up_after_the_last_retry() -> None:
    calls = {"n": 0}

    def handler(_request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(503)

    with pytest.raises(httpx.HTTPStatusError):
        retry.get_with_retries(_client(handler), "file.csv", sleep=_no_sleep)

    assert calls["n"] == MAX_RETRIES + 1
