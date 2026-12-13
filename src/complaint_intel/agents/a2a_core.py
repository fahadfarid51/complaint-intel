"""Minimal, dependency-light implementation of the A2A v1.0 JSON-RPC binding.

Implements what this project needs, following the v1.0 specification (a2a-protocol.org):
  - Agent Card served at  /.well-known/agent-card.json  (name, description, supportedInterfaces, version,
    capabilities, defaultInputModes, defaultOutputModes, skills)
  - JSON-RPC method       SendMessage  -> returns a Task (id, contextId, status.state, artifacts)
  - Task states used      TASK_STATE_COMPLETED, TASK_STATE_FAILED, TASK_STATE_INPUT_REQUIRED
  - Parts                 {"text": ...} and {"data": {...}}

Kept small on purpose so the protocol is readable in an interview. The official `a2a-sdk` package can replace
this module without changing the agents' skill functions.
"""

from __future__ import annotations

import json
import urllib.request
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable

PROTOCOL_VERSION = "1.0"
COMPLETED, FAILED, INPUT_REQUIRED, WORKING = (
    "TASK_STATE_COMPLETED", "TASK_STATE_FAILED", "TASK_STATE_INPUT_REQUIRED", "TASK_STATE_WORKING")


@dataclass
class Skill:
    id: str
    name: str
    description: str
    tags: list[str]
    examples: list[str] = field(default_factory=list)

    def card(self) -> dict:
        d = {"id": self.id, "name": self.name, "description": self.description, "tags": self.tags}
        if self.examples:
            d["examples"] = self.examples
        return d


@dataclass
class SkillResult:
    data: dict
    state: str = COMPLETED
    note: str = ""


@dataclass
class AgentSpec:
    name: str
    description: str
    skills: list[Skill]
    handler: Callable[[str, dict], SkillResult]   # (text, data) -> result
    version: str = "0.1.0"

    def agent_card(self, base_url: str) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "supportedInterfaces": [{"url": base_url.rstrip("/") + "/a2a", "protocolBinding": "JSONRPC",
                                     "protocolVersion": PROTOCOL_VERSION}],
            "version": self.version,
            "provider": {"organization": "complaint-intel", "url": "https://github.com/fahadfarid51/complaint-intel"},
            "capabilities": {"streaming": False, "pushNotifications": False},
            "defaultInputModes": ["text/plain", "application/json"],
            "defaultOutputModes": ["application/json"],
            "skills": [s.card() for s in self.skills],
        }


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def message_parts(message: dict) -> tuple[str, dict]:
    """Collect text and merged data from a Message's parts."""
    text, data = [], {}
    for part in message.get("parts", []):
        if "text" in part:
            text.append(part["text"])
        elif "data" in part and isinstance(part["data"], dict):
            data.update(part["data"])
    return "\n".join(text), data


def handle_jsonrpc(spec: AgentSpec, request: dict) -> dict:
    """Process one JSON-RPC request; always returns a JSON-RPC response object."""
    rid = request.get("id")
    if request.get("jsonrpc") != "2.0" or "method" not in request:
        return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32600, "message": "Invalid Request"}}
    if request["method"] != "SendMessage":
        return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": f"Method not found: {request['method']}"}}

    message = (request.get("params") or {}).get("message")
    if not isinstance(message, dict) or not message.get("parts"):
        return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32602, "message": "params.message with parts required"}}

    context_id = message.get("contextId") or str(uuid.uuid4())
    task_id = str(uuid.uuid4())
    text, data = message_parts(message)
    try:
        result = spec.handler(text, data)
        state, payload, note = result.state, result.data, result.note
    except Exception as e:   # surfaced as a failed task, not a transport error
        state, payload, note = FAILED, {"error": f"{type(e).__name__}: {e}"}, "skill raised an exception"

    status: dict = {"state": state, "timestamp": _now()}
    if note:
        status["message"] = {"messageId": str(uuid.uuid4()), "role": "ROLE_AGENT", "contextId": context_id,
                             "taskId": task_id, "parts": [{"text": note}]}
    task = {
        "id": task_id,
        "contextId": context_id,
        "status": status,
        "artifacts": [{"artifactId": str(uuid.uuid4()), "name": f"{spec.name}-result", "parts": [{"data": payload}]}],
        "history": [message],
    }
    return {"jsonrpc": "2.0", "id": rid, "result": {"task": task}}


def build_app(spec: AgentSpec, base_url: str):
    """Starlette ASGI app exposing the Agent Card and the JSON-RPC endpoint."""
    from starlette.applications import Starlette
    from starlette.requests import Request
    from starlette.responses import JSONResponse
    from starlette.routing import Route

    async def card(_: Request):
        return JSONResponse(spec.agent_card(base_url))

    async def rpc(request: Request):
        try:
            body = await request.json()
        except json.JSONDecodeError:
            return JSONResponse({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}})
        return JSONResponse(handle_jsonrpc(spec, body))

    return Starlette(routes=[Route("/.well-known/agent-card.json", card), Route("/a2a", rpc, methods=["POST"])])


# ---------------- client side ----------------

def make_message(text: str = "", data: dict | None = None, context_id: str | None = None) -> dict:
    parts = []
    if text:
        parts.append({"text": text})
    if data:
        parts.append({"data": data})
    msg = {"messageId": str(uuid.uuid4()), "role": "ROLE_USER", "parts": parts}
    if context_id:
        msg["contextId"] = context_id
    return msg


class A2AClient:
    """Talks to a remote agent over HTTP, or to an in-process AgentSpec (used by tests and single-process demo)."""

    def __init__(self, base_url: str | None = None, local_spec: AgentSpec | None = None, timeout: float = 120):
        self.base_url, self.local_spec, self.timeout = base_url, local_spec, timeout

    def get_card(self) -> dict:
        if self.local_spec:
            return self.local_spec.agent_card("local://" + self.local_spec.name)
        with urllib.request.urlopen(self.base_url.rstrip("/") + "/.well-known/agent-card.json", timeout=self.timeout) as r:
            return json.loads(r.read())

    def send(self, text: str = "", data: dict | None = None, context_id: str | None = None) -> dict:
        req = {"jsonrpc": "2.0", "id": str(uuid.uuid4()), "method": "SendMessage",
               "params": {"message": make_message(text, data, context_id)}}
        if self.local_spec:
            resp = handle_jsonrpc(self.local_spec, req)
        else:
            endpoint = self.get_card()["supportedInterfaces"][0]["url"]
            http_req = urllib.request.Request(endpoint, data=json.dumps(req).encode(),
                                              headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(http_req, timeout=self.timeout) as r:
                resp = json.loads(r.read())
        if "error" in resp:
            raise RuntimeError(f"A2A error {resp['error']}")
        return resp["result"]["task"]


def task_data(task: dict) -> dict:
    """First data part of the first artifact."""
    for art in task.get("artifacts", []):
        for p in art.get("parts", []):
            if "data" in p:
                return p["data"]
    return {}
