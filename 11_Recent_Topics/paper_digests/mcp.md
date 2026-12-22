<div align="center">

# 📄 Paper Digest: MCP — Model Context Protocol

**Anthropic 2024 · Open standard for agent-tool communication · Current spec: `2026-07-28`**

</div>

---

## One-Line Summary
A standardized protocol for connecting LLM agents to external tools, data sources, and APIs — the USB-C of AI agent tooling.

## Problem It Solves
Every agent framework reimplements tool integration from scratch. Connecting an agent to a database, an API, a file system, or a code interpreter requires framework-specific code. MCP provides one protocol that any LLM client can use to discover and invoke tools, and any tool server can implement.

## Key Concepts

| Concept | Description |
|---------|-------------|
| **MCP Server** | Exposes tools, resources, and prompts via the MCP protocol |
| **MCP Client** | The LLM agent that discovers and calls tools |
| **Tool** | A callable function with a schema (like OpenAPI for agent tools) |
| **Resource** | A data source the agent can read (file, database, API endpoint) |
| **Prompt** | A reusable prompt template the server exposes |
| **Transport** | stdio (local) or Streamable HTTP (remote). The original HTTP+SSE transport is deprecated |

## Tool Schema Example

```json
{
  "name": "search_pubmed",
  "description": "Search PubMed for biomedical literature",
  "inputSchema": {
    "type": "object",
    "properties": {
      "query": {"type": "string", "description": "Search query"},
      "max_results": {"type": "integer", "default": 10}
    },
    "required": ["query"]
  }
}
```

## MCP Server in Python (SDK v2: `MCPServer`)

> **Changed in the v2 Python SDK:** the server class is now `MCPServer`, imported from `mcp.server`. Older tutorials use `from mcp.server.fastmcp import FastMCP` — that is the v1 spelling. Install with `pip install "mcp[cli]"` (Python 3.11+).

```python
import os

from mcp.server import MCPServer
from pymongo import MongoClient

mcp = MCPServer("MongoDB Atlas MCP Server")
db = MongoClient(os.environ["MONGODB_URI"])["my_database"]

@mcp.tool()
def search_papers(query: str, max_results: int = 10) -> list[dict]:
    """Search the research paper corpus."""
    return list(db.papers.find(
        {"$text": {"$search": query}},
        {"score": {"$meta": "textScore"}}
    ).sort([("score", {"$meta": "textScore"})]).limit(max_results))

if __name__ == "__main__":
    mcp.run()
```

Run it with the SDK's CLI and call it from the v2 client:

```bash
uv run mcp dev server.py                               # MCP Inspector
uv run mcp run server.py --transport streamable-http   # serve over HTTP
```

```python
import asyncio

from mcp import Client


async def main() -> None:
    async with Client("http://localhost:8000/mcp") as client:
        result = await client.call_tool("search_papers", {"query": "agent memory"})
        print(result.structured_content)


asyncio.run(main())
```

## Claude Code + MCP

```json
// ~/.claude/settings.json — add MCP servers
{
  "mcpServers": {
    "mongodb-atlas": {
      "command": "python",
      "args": ["my_mcp_server.py"],
      "env": {"MONGODB_URI": "..."}
    }
  }
}
```

## What Changed in the `2026-07-28` Spec

The July 2026 revision is the largest change since MCP launched. The headline is a **stateless protocol core**.

| Change | Before | Now (`2026-07-28`) |
|--------|--------|--------------------|
| **Connection setup** | `initialize` / `initialized` handshake, then a session | No handshake. Each request carries its protocol version |
| **Sessions** | `Mcp-Session-Id` header ties requests to one server instance | Header removed — any replica can answer any request |
| **Capability discovery** | Learned during the handshake | Optional `server/discover` RPC |
| **Routing** | Gateway must parse the JSON body | Streamable HTTP requests must send `Mcp-Method` and `Mcp-Name` headers |
| **Server asks the client for something** | Server-initiated `elicitation/create`, `sampling/createMessage`, `roots/list` | Multi Round-Trip Requests: the server returns `resultType: "input_required"` and the client replies |
| **List caching** | None | `tools/list`, `prompts/list`, `resources/list`, `resources/read` carry `ttlMs` and `cacheScope` |
| **Long-running work** | Tasks in the core spec | Tasks moved to the `io.modelcontextprotocol/tasks` extension |
| **Extensions** | Everything in core | Tasks, MCP Apps and Enterprise Managed Authorization are versioned extensions |
| **Authorization** | Dynamic Client Registration (DCR) | Client ID Metadata Documents preferred; DCR deprecated but still works; issuer validation added |

**Deprecated, with at least a twelve-month window:** Roots, Sampling, Logging, and the legacy HTTP+SSE transport.

**Why you should care:** a stateless MCP server is an ordinary HTTP service. It scales behind a plain load balancer, runs on serverless platforms, and can be cached and routed by standard gateways. If your server depended on session identifiers, expect some migration work.

**SDK support:** the TypeScript, Python, Go and C# SDKs speak `2026-07-28`; Rust supports it in beta. In Python that is the `mcp` package, 2.x.

Source: [The 2026-07-28 Specification](https://blog.modelcontextprotocol.io/posts/2026-07-28/)

## vs A2A

MCP and A2A are complementary:
- **MCP**: Agent → Tool (agent invokes a function, gets back a result)
- **A2A**: Agent → Agent (agent delegates a task to another agent with full lifecycle management)

Use MCP when you're extending a single agent's capabilities. Use A2A when you need autonomous peer agents that can initiate work independently.

Since August 2026 both protocols are governed under the Linux Foundation's Agentic AI Foundation, so you can treat them as a matched pair rather than competing bets.

## Relevant Hackathon Ideas
All themes benefit from MCP: use it to expose MongoDB queries, satellite data APIs, PubMed search, and offset registries as agent tools without reinventing tool integration.

---

*See also: [A2A Protocol](a2a_protocol.md) · [Magentic-One](magentic_one.md)*
