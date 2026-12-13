import asyncio
import os

os.environ["COMPLAINT_INTEL_DEMO"] = "1"

from complaint_intel.agents.a2a_core import COMPLETED, A2AClient, handle_jsonrpc, task_data  # noqa: E402
from complaint_intel.agents.orchestrator import make_clients, run_workflow  # noqa: E402
from complaint_intel.agents.specialists import SPECS  # noqa: E402

TEXT = "My credit card charged a $40 late fee although my payment posted on time. Please refund it."


def test_agent_cards_have_required_a2a_fields():
    required = {"name", "description", "supportedInterfaces", "version", "capabilities",
                "defaultInputModes", "defaultOutputModes", "skills"}
    for spec in SPECS.values():
        card = spec.agent_card("http://localhost:1")
        assert required <= set(card)
        iface = card["supportedInterfaces"][0]
        assert iface["protocolBinding"] == "JSONRPC" and iface["protocolVersion"] == "1.0"
        assert all({"id", "name", "description", "tags"} <= set(s) for s in card["skills"])


def test_jsonrpc_errors():
    spec = SPECS["precedent"]
    assert handle_jsonrpc(spec, {"jsonrpc": "2.0", "id": 1, "method": "Nope"})["error"]["code"] == -32601
    assert handle_jsonrpc(spec, {"jsonrpc": "2.0", "id": 1, "method": "SendMessage", "params": {}})["error"]["code"] == -32602


def test_single_agent_task():
    task = A2AClient(local_spec=SPECS["intake"]).send(TEXT)
    assert task["status"]["state"] == COMPLETED
    assert task_data(task)["triage"]["label"] == "Credit card"


def test_full_workflow_ends_with_human_gate():
    out = run_workflow(TEXT, make_clients(local=True))
    assert out["status"] == "TASK_STATE_INPUT_REQUIRED"
    assert [t["agent"] for t in out["trace"]][0] == "intake" and out["trace"][-1]["agent"] == "response"
    assert out["precedent"]["k"] == 5


def test_mcp_tools_registered_and_callable():
    from complaint_intel.mcp_server.server import mcp

    async def run():
        names = {t.name for t in await mcp.list_tools()}
        assert {"triage_complaint", "similar_cases", "outcome_risk", "extract_facts", "company_trends"} <= names
        result = await mcp.call_tool("triage_complaint", {"text": TEXT})
        assert not result.is_error

    asyncio.run(run())
