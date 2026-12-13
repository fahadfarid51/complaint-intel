"""The structured facts we want pulled out of every complaint, and how they are scored."""

from __future__ import annotations

import json
import re

REMEDIES = ["refund", "correct_credit_report", "stop_collection", "restore_account_access",
            "explanation", "compensation", "cancel_or_close", "other"]
REGULATIONS = ["FCRA", "FDCPA", "TILA", "RESPA", "EFTA", "ECOA", "UDAAP", "FCBA"]

SCHEMA_DOC = f"""Return JSON with exactly these keys:
- "amount_disputed": number in USD or null (the main amount the consumer disputes; "$1,200.50" -> 1200.5)
- "incident_date": "YYYY-MM-DD" or null (the date of the problem, not the complaint date; null if unclear)
- "requested_remedy": one of {REMEDIES}
- "regulations_cited": list, subset of {REGULATIONS} (only if the consumer names the law or clearly invokes it)
- "urgency": "low" | "medium" | "high" (high = ongoing financial harm, e.g. frozen funds, foreclosure, wage garnishment)
- "summary": one sentence, at most 30 words, neutral tone
Note: the CFPB masks personal details as XXXX; never invent masked values."""

SYSTEM = "You extract structured facts from consumer financial complaints. Output valid JSON only."


def build_prompt(narrative: str) -> str:
    return f"{SCHEMA_DOC}\n\nCOMPLAINT:\n{narrative}"


def parse(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    return validate(d)


def validate(d: dict) -> dict | None:
    """Coerce into the schema; returns None if unusable (counted as a format failure)."""
    try:
        amt = d.get("amount_disputed")
        amt = None if amt in (None, "", "null") else float(str(amt).replace("$", "").replace(",", ""))
        date = d.get("incident_date")
        date = date if isinstance(date, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", date) else None
        remedy = d.get("requested_remedy") if d.get("requested_remedy") in REMEDIES else "other"
        regs = sorted({r for r in (d.get("regulations_cited") or []) if r in REGULATIONS})
        urgency = d.get("urgency") if d.get("urgency") in ("low", "medium", "high") else "medium"
        summary = str(d.get("summary", ""))[:300]
    except (TypeError, ValueError, AttributeError):
        return None
    return {"amount_disputed": amt, "incident_date": date, "requested_remedy": remedy,
            "regulations_cited": regs, "urgency": urgency, "summary": summary}


def field_scores(pred: dict | None, gold: dict) -> dict:
    """Per-field correctness against the hand-verified gold set."""
    if pred is None:
        return {"valid_json": 0, "amount": 0, "date": 0, "remedy": 0, "urgency": 0, "regulations_f1": 0.0}
    def close(a, b):
        return (a is None and b is None) or (a is not None and b is not None and abs(a - b) <= max(1.0, 0.01 * abs(b)))
    p, g = set(pred["regulations_cited"]), set(gold["regulations_cited"])
    f1 = 1.0 if not p and not g else (2 * len(p & g) / (len(p) + len(g)) if (p or g) else 0.0)
    return {
        "valid_json": 1,
        "amount": int(close(pred["amount_disputed"], gold["amount_disputed"])),
        "date": int(pred["incident_date"] == gold["incident_date"]),
        "remedy": int(pred["requested_remedy"] == gold["requested_remedy"]),
        "urgency": int(pred["urgency"] == gold["urgency"]),
        "regulations_f1": f1,
    }
