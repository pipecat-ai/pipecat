# Optional HydraDB grounding example

This example demonstrates a bounded, one-hop read from a graph during a voice turn. It is not a general HydraDB service integration or an authorization layer.

## Design

The application fixes an authorized numeric entity ID, graph, cell and namespace for the session. A fixed parameterized OpenCypher query retrieves direct dependency vertex IDs. The example bounds the query to 16 rows, response to 16 KiB and waiting time to 200 ms. The session is owned by the application. No redirects, transcript upload, graph writes, arbitrary Cypher, or extra LLM calls are performed. Only numeric evidence is attached as untrusted reference data to a turn-local context; the shared conversation history is not mutated. A missing, malformed or failed result forwards the original frame unchanged. Cancellation propagates. Speculative, upstream and tool-enabled contexts are passed through; the example is intentionally tool-free.

The timeout bounds local waiting, not remote database execution. The HTTP response can be closed while the server is still processing; server-side query limits are also necessary. Results are bounded and may be incomplete. This example does not follow pagination or claim a complete dependency graph.

## Disposable graph recipe

Use a dedicated disposable HydraDB graph and cell, not production data. Follow the server's [connection and setup documentation](https://github.com/hydra-db/hydradb/blob/main/USING-HYDRADB.md). Configure the operator-provided URL, graph ID, cell ID, token, and optional namespace. HTTPS is required except for local development. Use a graph-scoped credential and avoid placing it in logs or source control.

Using an authorized disposable graph, run these queries through the documented query endpoint:

```cypher
MERGE (a {id: 990001})-[:DEPENDS_ON]->(b {id: 990002})
MATCH (a {id: 990001})-[:DEPENDS_ON]->(b) RETURN b.id AS id LIMIT 16
```

The expected typed result contains vertex_id 990002. Set HYDRADB_ENTITY_ID=990001. After testing, delete only the disposable fixture IDs:

```cypher
MATCH (a {id: 990001}) DETACH DELETE a
MATCH (a {id: 990002}) DETACH DELETE a
```

## Voice demo and tests

Provide the usual Deepgram, Google and Cartesia credentials, and HYDRADB_URL, HYDRADB_GRAPH_ID, HYDRADB_CELL_ID, HYDRADB_TOKEN, HYDRADB_ENTITY_ID and optionally HYDRADB_NAMESPACE. Install the example's service extras using the repository's normal examples setup. Run the demo with the usual Pipecat runner, e.g. `uv run python examples/rag/rag-hydradb.py -t webrtc`.

Offline HTTP tests: `uv run pytest examples/rag/test_hydradb_query.py`.
Frame tests: `uv run pytest examples/rag/test_hydradb_grounding.py`.

The fake HTTP suite exercises bounded payloads, strict typed decoding, HTTP errors, request parameterization, cancellation and timeout. The frame suite checks context isolation and speculative bypass. Live server and provider validation remain necessary before claiming interoperability.
