"""sentinel-mcp through a real MCP client session (in-process transport, no network)."""

import json

import anyio
import pytest

pytest.importorskip("langgraph")
pytest.importorskip("mcp")

from mcp import Client  # noqa: E402

from sentinel.agents.fake import FakeLLM  # noqa: E402
from sentinel.agents.graph import Investigator  # noqa: E402
from sentinel.agents.mcp_server import build_server  # noqa: E402
from sentinel.agents.tools import GrayZone, Toolkit, Workspace  # noqa: E402


def _data(result):
    assert not result.is_error, result.content
    return json.loads(result.content[0].text)


def test_mcp_tools_end_to_end(aml, aml_artifacts):
    ws = Workspace(aml[0], aml_artifacts[0])
    inv = Investigator(Toolkit(ws), FakeLLM(), zone=GrayZone(low=0.0, high=0.0))
    server = build_server(inv)

    async def main():
        async with Client(server) as c:
            names = {t.name for t in (await c.list_tools()).tools}
            assert {
                "score_transaction",
                "find_patterns",
                "investigate_case",
                "review_case",
            } <= names

            alerts = _data(await c.call_tool("list_alerts", {"band": "all", "limit": 400}))[
                "alerts"
            ]
            assert alerts
            scored = _data(
                await c.call_tool("score_transaction", {"edge_id": alerts[0]["edge_id"]})
            )
            assert scored["reasons"] and "is_laundering" not in json.dumps(scored)

            pending = None
            for a in alerts:
                d = _data(await c.call_tool("investigate_case", {"edge_id": a["edge_id"]}))
                if d["status"] == "pending_review":
                    pending = d
                    break
            if pending is None:
                pytest.skip("no block recommended on this sample")
            done = _data(
                await c.call_tool(
                    "review_case",
                    {"case_id": pending["case_id"], "decision": "approve", "analyst": "amo"},
                )
            )
            assert done["status"] == "approved"
            again = _data(
                await c.call_tool(
                    "review_case",
                    {"case_id": pending["case_id"], "decision": "approve", "analyst": "amo"},
                )
            )
            assert "error" in again
            case = _data(await c.call_tool("get_case", {"case_id": pending["case_id"]}))
            assert case["final_action"] == "block_and_file_sar"
            assert [e["event"] for e in case["audit"]][-1] == "decided"

            prompt = await c.get_prompt("investigate_alert", {"edge_id": "1"})
            assert "review_case" in str(prompt)

    anyio.run(main)
