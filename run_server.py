"""Thin wrapper for `mcp dev` which needs a standalone file (no relative imports)."""

from codebase_qa_mcp.server import mcp

if __name__ == "__main__":
    mcp.run(transport="stdio")
