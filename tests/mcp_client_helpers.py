#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""An MCP client connected to a fake stdio MCP server.

``fake_mcp_client()`` patches the stdio transport and the session class that
``pipecat.services.mcp_service`` imports, so an ``MCPClient`` connects to a
server that offers one tool, ``lookup``, and reports when its connection
closes.
"""

import contextlib
from collections.abc import AsyncIterator, Callable, Iterator
from types import SimpleNamespace
from unittest.mock import patch

from mcp import StdioServerParameters

from pipecat.services.mcp_service import MCPClient


class FakeMCPSession:
    """Stands in for ``mcp.ClientSession``, serving the one tool."""

    def __init__(self, read_stream, write_stream):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info):
        return False

    async def initialize(self):
        pass

    async def list_tools(self, params=None):
        tool = SimpleNamespace(
            name="lookup",
            description="Look something up.",
            input_schema={"properties": {}, "required": []},
        )
        return SimpleNamespace(tools=[tool], next_cursor=None)


@contextlib.contextmanager
def fake_mcp_client(on_close: Callable[[], None]) -> Iterator[MCPClient]:
    """An MCP client whose server connection calls ``on_close`` when it closes."""

    @contextlib.asynccontextmanager
    async def stdio_client(params) -> AsyncIterator[tuple[None, None]]:
        try:
            yield (None, None)
        finally:
            on_close()

    with (
        patch("pipecat.services.mcp_service.stdio_client", stdio_client),
        patch("pipecat.services.mcp_service.ClientSession", FakeMCPSession),
    ):
        yield MCPClient(server_params=StdioServerParameters(command="fake-mcp-server"))
