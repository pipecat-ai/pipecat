import asyncio
import json
from contextlib import asynccontextmanager

import pytest

from hydradb_query import MAX_BYTES, MAX_ROWS, QUERY, HydraDependencyLookup, decode_ids


def response(*ids):
    return json.dumps(
        {"columns": ["id"], "rows": [[{"type": "vertex_id", "value": i}] for i in ids]}
    ).encode()


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        (response(2, 3, 2), [2, 3]),
        (response(), []),
        (response(True), []),
        (response(-1), []),
        (response(*range(MAX_ROWS + 1)), []),
        (b"not json", []),
        (b'{"columns":["id"],"rows":[[{"type":"null"}]]}', []),
        (b'{"columns":["id"],"rows":[[{"type":"integer","value":2}]]}', []),
        (b'{"error":{"code":"internal"}}', []),
        (b" " * (MAX_BYTES + 1), []),
    ],
)
def test_decode(payload, expected):
    assert decode_ids(payload) == expected


class FakeResponse:
    def __init__(self, payload, status=200, wait=None):
        self.payload = payload
        self.status = status
        self.content = self
        self.wait = wait

    async def iter_chunked(self, _size):
        if self.wait is not None:
            await self.wait.wait()
        yield self.payload


class FakeSession:
    def __init__(self, reply):
        self.reply = reply
        self.calls = []
        self.exits = 0

    @asynccontextmanager
    async def post(self, url, **kwargs):
        self.calls.append((url, kwargs))
        try:
            yield self.reply
        finally:
            self.exits += 1


def make_lookup(session, **kwargs):
    return HydraDependencyLookup(
        session,
        base_url="http://127.0.0.1:8443",
        graph_id="test",
        cell_id="cell-0",
        token="test-token",
        namespace="test-namespace",
        **kwargs,
    )


def test_parameterized_bounded_request():
    session = FakeSession(FakeResponse(response(2, 3)))
    assert asyncio.run(make_lookup(session).lookup(1)) == [2, 3]
    url, kwargs = session.calls[0]
    assert url == "http://127.0.0.1:8443/v1/graphs/test/query"
    assert kwargs["json"] == {
        "cell_id": "cell-0", "query": QUERY, "parameters": {"src": 1}, "page_size": MAX_ROWS
    }
    assert kwargs["headers"]["X-Graph-Namespace"] == "test-namespace"
    assert kwargs["allow_redirects"] is False
    assert session.exits == 1


@pytest.mark.parametrize("status", [301, 401, 422, 500])
def test_http_failure(status):
    session = FakeSession(FakeResponse(response(2), status=status))
    assert asyncio.run(make_lookup(session).lookup(1)) == []
    assert session.exits == 1


def test_invalid_id_skips_http():
    session = FakeSession(FakeResponse(response(2)))
    assert asyncio.run(make_lookup(session).lookup(True)) == []
    assert not session.calls


def test_oversized_response():
    session = FakeSession(FakeResponse(b"x" * (MAX_BYTES + 1)))
    assert asyncio.run(make_lookup(session).lookup(1)) == []
    assert session.exits == 1


def test_timeout_closes_response():
    async def run():
        session = FakeSession(FakeResponse(response(2), wait=asyncio.Event()))
        assert await make_lookup(session, deadline=0.01).lookup(1) == []
        assert session.exits == 1

    asyncio.run(run())


def test_cancellation_propagates():
    async def run():
        session = FakeSession(FakeResponse(response(2), wait=asyncio.Event()))
        task = asyncio.create_task(make_lookup(session).lookup(1))
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert session.exits == 1

    asyncio.run(run())
