"""MCP dashboard helpers: create-payload normalisation, env redaction/summary, dashboard-driven MCP OAuth worker.

Wraps the same config layer the CLI uses (hermes_cli.mcp_config); stdio ``env``
secrets are redacted on read.
"""

import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional

if TYPE_CHECKING:  # pragma: no cover - annotation only
    from tools.mcp.auth.flows import DashboardOAuthFlow
from hermes_cli.web_models import MCPServerCreate


def normalize_mcp_server_create(body: MCPServerCreate) -> tuple[str, dict[str, Any], Optional[str]]:
    """Validate a Dashboard MCP create request and build its safe config.

    The returned config never contains the Bearer token; callers persist it via
    the shared Bearer helper once inside the intended profile scope. Shared by
    the MCP page and the Profile Builder so both enforce one transport/auth contract.

    Delegates to ``hermes_cli.mcp_management`` so the Dashboard and the gateway
    API validate MCP create payloads through exactly one implementation.
    """
    from hermes_cli.mcp_management import normalize_mcp_server_create

    return normalize_mcp_server_create({
        "name": body.name,
        "url": body.url,
        "command": body.command,
        "args": body.args,
        "env": body.env,
        "auth": body.auth,
        "bearer_token": (
            body.bearer_token.get_secret_value() if body.bearer_token is not None else None
        ),
    })


def _redact_mcp_env(env: dict[str, Any]) -> dict[str, str]:
    """Mask secret-shaped MCP env values for read responses."""
    from hermes_cli.mcp_management import redact_mcp_env

    return redact_mcp_env(env)


def _mcp_server_summary(
    name: str, cfg: dict[str, Any], plugin: str | None = None, *, description: str | None = None
) -> dict[str, Any]:
    from hermes_cli.mcp_management import mcp_server_summary

    out = mcp_server_summary(name, cfg)
    out.update(source="plugin" if plugin is not None else "config", plugin=plugin)
    if description:
        out["description"] = description
    return out


_mcp_oauth_flows: "dict[str, DashboardOAuthFlow]" = {}
_mcp_oauth_transactions: dict[tuple[str, str], threading.Lock] = {}
_mcp_oauth_transactions_lock = threading.Lock()


def pending_oauth_flow_count() -> int:
    """Sign-ins whose worker still waits on its callback; the callback state lives only in this process."""
    return sum(not flow.worker_done for flow in list(_mcp_oauth_flows.values()))


def _mcp_oauth_transaction(flow) -> threading.Lock:
    key = (flow.hermes_home, flow.server_name)
    with _mcp_oauth_transactions_lock:
        return _mcp_oauth_transactions.setdefault(key, threading.Lock())


def _run_dashboard_mcp_oauth(flow, cfg: dict) -> None:
    from tools.connectors.mcp_oauth import run_worker

    with _mcp_oauth_transaction(flow):
        run_worker(flow.hermes_home, flow.server_name, cfg, flow.reconnect_live, flow=flow)
