"""Bounded, read-only dependency lookup for the HydraDB grounding example."""

import asyncio
import json
import math
import re
from urllib.parse import urlsplit

import aiohttp

MAX_ROWS = 16
MAX_BYTES = 16384
MAX_ID = (1 << 63) - 1
QUERY = "MATCH (a {id: $src})-[:DEPENDS_ON]->(b) RETURN b.id AS id LIMIT 16"


def _valid_id(value: object) -> bool:
    return type(value) is int and 0 <= value <= MAX_ID


def decode_ids(payload: bytes) -> list[int]:
    """Decode only bounded typed vertex IDs from the expected response.

    Args:
        payload: Complete JSON response, subject to the byte limit.

    Returns:
        Deduplicated vertex IDs in server order, or an empty list for invalid data.
    """
    if len(payload) > MAX_BYTES:
        return []
    try:
        data = json.loads(payload)
    except (ValueError, RecursionError):
        return []
    if not isinstance(data, dict) or "error" in data or data.get("columns") != ["id"]:
        return []
    rows = data.get("rows")
    if not isinstance(rows, list) or len(rows) > MAX_ROWS:
        return []
    result = []
    for row in rows:
        if not isinstance(row, list) or len(row) != 1 or not isinstance(row[0], dict):
            return []
        cell = row[0]
        value = cell.get("value")
        if cell.get("type") != "vertex_id" or not _valid_id(value):
            return []
        if value not in result:
            result.append(value)
    return result


class HydraDependencyLookup:
    """Read one-hop dependency IDs using an application-owned HTTP session."""

    def __init__(
        self,
        session: aiohttp.ClientSession,
        *,
        base_url: str,
        graph_id: str,
        cell_id: str,
        token: str,
        namespace: str | None = None,
        deadline: float = 0.2,
    ):
        """Configure a fixed graph and retrieval budget.

        Args:
            session: Caller-owned session; this class does not close it.
            base_url: Trusted query API origin, HTTPS except for local development.
            graph_id: Operator-configured graph identifier.
            cell_id: Operator-configured partition identifier.
            token: Graph-scoped bearer token.
            namespace: Optional operator-configured graph namespace.
            deadline: Positive finite deadline in seconds, at most one second.
        """
        origin = urlsplit(base_url)
        if (
            not origin.hostname
            or origin.username is not None
            or origin.password is not None
            or origin.path not in ("", "/")
            or origin.query
            or origin.fragment
            or (
                origin.scheme != "https"
                and not (
                    origin.scheme == "http" and origin.hostname in ("localhost", "127.0.0.1", "::1")
                )
            )
        ):
            raise ValueError("Expected a trusted HTTPS origin or local HTTP origin")
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", graph_id):
            raise ValueError("Invalid graph identifier")
        if not cell_id or not token or not math.isfinite(deadline) or not 0 < deadline <= 1:
            raise ValueError("A cell, token and finite deadline in (0, 1] are required")
        self._session = session
        self._url = f"{base_url.rstrip('/')}/v1/graphs/{graph_id}/query"
        self._cell_id = cell_id
        self._deadline = deadline
        self._headers = {"Authorization": f"Bearer {token}", "Accept": "application/json"}
        if namespace:
            self._headers["X-Graph-Namespace"] = namespace

    async def lookup(self, entity_id: int) -> list[int]:
        """Return bounded dependency IDs or no evidence on timeout or failure.

        Args:
            entity_id: Numeric ID resolved and authorized by the application.

        Returns:
            At most MAX_ROWS distinct source IDs. Cancellation propagates.
        """
        if not _valid_id(entity_id):
            return []
        body = {
            "cell_id": self._cell_id,
            "query": QUERY,
            "parameters": {"src": entity_id},
            "page_size": MAX_ROWS,
        }
        try:
            async with asyncio.timeout(self._deadline):
                async with self._session.post(
                    self._url, json=body, headers=self._headers, allow_redirects=False
                ) as response:
                    if response.status != 200:
                        return []
                    payload = bytearray()
                    async for chunk in response.content.iter_chunked(4096):
                        if len(payload) + len(chunk) > MAX_BYTES:
                            return []
                        payload.extend(chunk)
                    return decode_ids(bytes(payload))
        except (TimeoutError, aiohttp.ClientError, ValueError):
            return []
