# MCP Examples

These examples show how to connect Pipecat's `MCPClient` (`pipecat.services.mcp_service`) to external Model Context Protocol servers over stdio and Streamable HTTP.

## Files

- `mcp-stdio.py` — Connects to a local stdio MCP server using `StdioServerParameters`.
- `mcp-streamable-http.py` — Connects to a remote Streamable HTTP MCP server using `StreamableHttpParameters`.
- `mcp-streamable-http-gemini-live.py` — Streams tools from a remote Streamable HTTP MCP server into Gemini Live.
- `mcp-multiple-mcp.py` — Combines multiple stdio and Streamable HTTP MCP servers in a single pipeline.

## Keyless Streamable HTTP Testing Example

To test `StreamableHttpParameters` without configuring a personal access token first, you can point `MCPClient` at a keyless, read-only public endpoint such as [Health Vietnam MCP](https://healthvietnam.com/mcp) (`12` read-only educational health-reference tools covering medical guides, `60` calculators, and `52` health quiz methodologies; [repository](https://github.com/healthvietnam/healthvietnam.com)):

```python
from mcp.client.session_group import StreamableHttpParameters
from pipecat.services.mcp_service import MCPClient

mcp = MCPClient(
    server_params=StreamableHttpParameters(
        url="https://healthvietnam.com/mcp",
        headers={"User-Agent": "pipecat-mcp/1.0"},
    )
)
```

- Setting an explicit `User-Agent` header avoids `HTTP 403` blocks from Cloudflare-fronted endpoints that reject default Python HTTP client user agents.
- Treat hosted public endpoints as educational/reference resources only and avoid sending personally identifiable or sensitive voice transcripts/health details to external servers.
