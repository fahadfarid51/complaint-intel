"""MCP server: exposes complaint-intel as tools any MCP client (e.g. Claude Desktop) can call.

    python -m complaint_intel.mcp_server.server                  # stdio (for desktop clients)
    python -m complaint_intel.mcp_server.server --http 8765      # streamable HTTP

MCP connects an agent to tools and data. (A2A, in complaint_intel.agents, connects agents to each other.)
Every tool is read-only: nothing here changes data or contacts a consumer.
"""

from __future__ import annotations

import argparse

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

from complaint_intel.service import get_service

READ_ONLY = ToolAnnotations(readOnlyHint=True, openWorldHint=False)

mcp = MCPServer(
    name="complaint-intel",
    instructions=(
        "Tools for triaging consumer financial complaints (CFPB data). "
        "Use triage_complaint first, then similar_cases or outcome_risk for context. "
        "Results support a human analyst; they are not decisions."
    ),
)


@mcp.tool(annotations=READ_ONLY)
def triage_complaint(text: str) -> dict:
    """Classify a complaint into a product category, with confidence and an auto/human_review routing decision."""
    return get_service().triage(text)


@mcp.tool(annotations=READ_ONLY)
def similar_cases(text: str, k: int = 5) -> list[dict]:
    """Retrieve the k most similar past complaints, with their product, issue and how the company resolved them."""
    return get_service().similar_cases(text, max(1, min(k, 20)))


@mcp.tool(annotations=READ_ONLY)
def outcome_risk(text: str, product: str = "unknown", company: str = "unknown") -> dict:
    """Probability the complaint ends in monetary relief, regulatory terms it invokes, and a priority level."""
    return get_service().risk(text, product=product, company=company)


@mcp.tool(annotations=READ_ONLY)
def extract_facts(text: str) -> dict:
    """Extract structured facts: disputed amount, incident date, requested remedy, regulations cited, urgency."""
    return get_service().extract(text)


@mcp.tool(annotations=READ_ONLY)
def company_trends(company: str, months: int = 12) -> dict:
    """Complaint volume by month, top issues, monetary-relief and timely-response rates for one company."""
    return get_service().company_trends(company, months)


@mcp.resource("complaint-intel://info")
def info() -> dict:
    """Which models are loaded, label set, and whether the server runs in demo mode."""
    return get_service().info()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--http", type=int, default=None, help="serve streamable HTTP on this port")
    args = ap.parse_args()
    if args.http:
        mcp.run(transport="streamable-http", port=args.http)
    else:
        mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
