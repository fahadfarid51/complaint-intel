"""Orchestrator: discovers the specialist agents by their Agent Cards and runs the triage workflow over A2A.

    python -m complaint_intel.agents.orchestrator "My bank charged me three overdraft fees..."      # HTTP agents
    python -m complaint_intel.agents.orchestrator --local "..."                                   # in-process
    python -m complaint_intel.agents.orchestrator --serve --port 9100                              # as an A2A agent

Workflow (intake must finish first; risk and precedent are independent; response needs all three):

    intake ──► risk ──────┐
          └──► precedent ─┴──► response ──► human approval gate

The final task is always TASK_STATE_INPUT_REQUIRED: the system recommends, a person decides.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

from complaint_intel.agents.a2a_core import (INPUT_REQUIRED, A2AClient, AgentSpec, Skill, SkillResult, build_app,
                                             task_data)
from complaint_intel.agents.specialists import DEFAULT_PORTS, SPECS


def make_clients(local: bool) -> dict[str, A2AClient]:
    if local:
        return {name: A2AClient(local_spec=spec) for name, spec in SPECS.items()}
    urls = {name: os.environ.get(f"{name.upper()}_AGENT_URL", f"http://localhost:{port}")
            for name, port in DEFAULT_PORTS.items()}
    return {name: A2AClient(base_url=url) for name, url in urls.items()}


def run_workflow(text: str, clients: dict[str, A2AClient], company: str = "unknown") -> dict:
    trace = []

    def call(name, data=None, context_id=None):
        t = time.perf_counter()
        task = clients[name].send(text, data, context_id)
        trace.append({"agent": name, "state": task["status"]["state"], "ms": round((time.perf_counter() - t) * 1000)})
        return task

    intake_task = call("intake")
    ctx = intake_task["contextId"]
    intake = task_data(intake_task)

    with ThreadPoolExecutor(max_workers=2) as pool:
        f_risk = pool.submit(call, "risk", {"triage": intake["triage"], "company": company}, ctx)
        f_prec = pool.submit(call, "precedent", {"k": 5}, ctx)
        risk, precedent = task_data(f_risk.result()), task_data(f_prec.result())

    resp_task = call("response", {"triage": intake["triage"], "extraction": intake["extraction"],
                                  "risk": risk, "precedent": precedent}, ctx)
    return {
        "context_id": ctx,
        "triage": intake["triage"],
        "facts": intake["extraction"],
        "risk": risk,
        "precedent": precedent,
        "draft_response": task_data(resp_task),
        "status": resp_task["status"]["state"],
        "agents_discovered": {n: c.get_card()["name"] for n, c in clients.items()},
        "trace": trace,
    }


def orchestrator_spec(local: bool) -> AgentSpec:
    clients = make_clients(local)

    def handler(text, data):
        result = run_workflow(text, clients, data.get("company", "unknown"))
        return SkillResult(result, state=INPUT_REQUIRED, note="Triage complete; analyst approval required")

    return AgentSpec(
        "complaint-orchestrator", "Runs end-to-end complaint triage by coordinating the intake, risk, precedent and response agents.",
        [Skill("triage_workflow", "Full triage", "Classify, score risk, find precedents and draft a reply", ["workflow", "a2a"])],
        handler)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("text", nargs="?")
    ap.add_argument("--company", default="unknown")
    ap.add_argument("--local", action="store_true", help="run all agents in this process")
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--port", type=int, default=9100)
    args = ap.parse_args()

    if args.serve:
        import uvicorn

        uvicorn.run(build_app(orchestrator_spec(args.local), f"http://localhost:{args.port}"), host="0.0.0.0", port=args.port)
        return
    if not args.text:
        ap.error("give a complaint text, or --serve")
    print(json.dumps(run_workflow(args.text, make_clients(args.local), args.company), indent=2, default=str))


if __name__ == "__main__":
    main()
