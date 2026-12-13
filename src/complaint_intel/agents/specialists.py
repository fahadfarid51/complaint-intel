"""The four specialist agents. Each is an independent A2A server with its own Agent Card.

  intake    : what is this complaint? (fine-tuned triage + fact extraction)
  risk      : how much does it matter? (calibrated outcome risk + regulatory flags)
  precedent : what happened in similar cases? (RAG retrieval over past complaints)
  response  : draft a reply for the analyst, grounded in the other agents' outputs

Run one:  python -m complaint_intel.agents.specialists intake --port 9101
"""

from __future__ import annotations

import argparse
import json

from complaint_intel.agents.a2a_core import COMPLETED, INPUT_REQUIRED, AgentSpec, Skill, SkillResult, build_app
from complaint_intel.service import get_service

DEFAULT_PORTS = {"intake": 9101, "risk": 9102, "precedent": 9103, "response": 9104}


def _intake(text: str, data: dict) -> SkillResult:
    svc = get_service()
    triage = svc.triage(text)
    facts = svc.extract(text)
    return SkillResult({"triage": triage, "extraction": facts})


def _risk(text: str, data: dict) -> SkillResult:
    triage = data.get("triage", {})
    r = get_service().risk(text, product=triage.get("label", "unknown"), company=data.get("company", "unknown"))
    return SkillResult(r)


def _precedent(text: str, data: dict) -> SkillResult:
    return SkillResult(get_service().precedent_summary(text, int(data.get("k", 5))))


RESPONSE_SYSTEM = (
    "You draft a first reply from a bank's complaints team to a consumer. Be factual, polite, and specific to "
    "their issue. Do not admit liability, promise outcomes or invent account details. Mention the next concrete "
    "step and a timeframe for follow-up. Under 150 words. A human analyst will review and edit the draft."
)


def _response(text: str, data: dict) -> SkillResult:
    from complaint_intel.approaches.llm_client import LLMClient

    svc = get_service()
    llm_cfg = dict(svc.cfg.llm)
    if svc.demo:
        llm_cfg["provider"] = "dummy"
    context = {
        "category": data.get("triage", {}).get("label"),
        "facts": data.get("extraction", {}).get("facts"),
        "priority": data.get("risk", {}).get("priority"),
        "how_similar_cases_were_resolved": data.get("precedent", {}).get("outcomes_of_similar_cases"),
    }
    prompt = f"CASE CONTEXT (from other agents):\n{json.dumps(context, indent=2)}\n\nCOMPLAINT:\n{text}"
    r = LLMClient(llm_cfg).complete(RESPONSE_SYSTEM, prompt)
    draft = r.text if not svc.demo else "[demo draft] Thank you for contacting us about this issue. We are reviewing it and will follow up within 15 days."
    # Every draft needs a human; high-priority cases are explicitly flagged as blocking.
    state = INPUT_REQUIRED
    note = "Draft ready for analyst review" + (" (HIGH priority)" if context["priority"] == "high" else "")
    return SkillResult({"draft": draft, "grounding": context}, state=state, note=note)


SPECS = {
    "intake": AgentSpec(
        "complaint-intake-agent", "Classifies a consumer financial complaint and extracts structured facts.",
        [Skill("triage", "Triage complaint", "Product category, confidence and auto/human routing", ["classification", "routing"],
               ["I was charged twice on my credit card"]),
         Skill("extract", "Extract facts", "Amount, incident date, remedy, regulations cited, urgency", ["extraction"])],
        _intake),
    "risk": AgentSpec(
        "complaint-risk-agent", "Scores the likelihood of monetary relief and flags regulatory exposure.",
        [Skill("outcome_risk", "Outcome risk", "Calibrated probability of monetary relief and priority level", ["risk", "calibration"])],
        _risk),
    "precedent": AgentSpec(
        "complaint-precedent-agent", "Finds similar past complaints and how companies resolved them.",
        [Skill("similar_cases", "Similar cases", "Top-k similar past complaints with outcomes (retrieval)", ["rag", "retrieval"])],
        _precedent),
    "response": AgentSpec(
        "complaint-response-agent", "Drafts a reply grounded in triage, risk and precedent; always requires human review.",
        [Skill("draft_response", "Draft response", "Consumer reply draft for analyst approval", ["generation", "human-in-the-loop"])],
        _response),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("agent", choices=list(SPECS))
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--public_url", default=None, help="URL other agents use to reach this one")
    args = ap.parse_args()
    import uvicorn

    port = args.port or DEFAULT_PORTS[args.agent]
    base = args.public_url or f"http://localhost:{port}"
    uvicorn.run(build_app(SPECS[args.agent], base), host=args.host, port=port)


if __name__ == "__main__":
    main()
