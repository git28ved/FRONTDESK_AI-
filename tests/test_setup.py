"""Smoke test: proves the environment is set up correctly."""


def test_package_imports():
    import frontdesk  # noqa: F401


def test_mcp_v2_is_installed():
    # v2 renamed FastMCP to MCPServer (decision D-06); this fails on v1.
    from mcp.server import MCPServer  # noqa: F401
