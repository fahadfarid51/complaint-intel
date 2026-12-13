"""Thin LLM wrapper: one place for provider, retries, disk cache and token accounting.

provider "anthropic" needs ANTHROPIC_API_KEY in the environment.
provider "dummy" is an offline stand-in used by the tests and CI (no network, no key).
"""

from __future__ import annotations

import difflib
import hashlib
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

from complaint_intel.config import resolve


@dataclass
class LLMResponse:
    text: str
    input_tokens: int
    output_tokens: int
    cached: bool = False


class LLMClient:
    def __init__(self, cfg_llm):
        self.provider = cfg_llm["provider"]
        self.model = cfg_llm["model"]
        self.max_tokens = cfg_llm.get("max_tokens", 300)
        self.temperature = cfg_llm.get("temperature", 0.0)
        self.cache_dir = resolve(cfg_llm.get("cache_dir", ".cache/llm"))
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._client = None
        if self.provider == "anthropic":
            import anthropic  # imported lazily so the offline tests don't need it

            self._client = anthropic.Anthropic()

    def _key(self, system: str, prompt: str) -> Path:
        h = hashlib.sha256(json.dumps([self.provider, self.model, system, prompt]).encode()).hexdigest()
        return self.cache_dir / f"{h}.json"

    def complete(self, system: str, prompt: str) -> LLMResponse:
        path = self._key(system, prompt)
        if path.exists():
            d = json.loads(path.read_text())
            return LLMResponse(d["text"], d["input_tokens"], d["output_tokens"], cached=True)

        if self.provider == "dummy":
            resp = self._dummy(system, prompt)
        elif self.provider == "anthropic":
            resp = self._anthropic(system, prompt)
        else:
            raise ValueError(f"unknown llm provider: {self.provider}")

        path.write_text(json.dumps(resp.__dict__))
        return resp

    def _anthropic(self, system: str, prompt: str, retries: int = 4) -> LLMResponse:
        for attempt in range(retries):
            try:
                msg = self._client.messages.create(
                    model=self.model,
                    max_tokens=self.max_tokens,
                    temperature=self.temperature,
                    system=system,
                    messages=[{"role": "user", "content": prompt}],
                )
                text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
                return LLMResponse(text, msg.usage.input_tokens, msg.usage.output_tokens)
            except Exception:  # rate limits / transient errors
                if attempt == retries - 1:
                    raise
                time.sleep(2 ** attempt * 2)
        raise RuntimeError("unreachable")

    @staticmethod
    def _dummy(system: str, prompt: str) -> LLMResponse:
        """Deterministic offline answer: picks the first listed label whose words appear in the complaint."""
        labels = re.findall(r"^- (.+)$", prompt, flags=re.M)
        complaint = prompt.split("COMPLAINT:")[-1].lower()
        choice = next((l for l in labels if any(w in complaint for w in l.lower().split()[:2])), labels[0] if labels else "Other")
        text = json.dumps({"label": choice, "confidence": 0.5})
        return LLMResponse(text, len(prompt) // 4, len(text) // 4)


def parse_label(text: str, labels: list[str]) -> tuple[str, float]:
    """Read {"label", "confidence"} from model output and snap the label onto the allowed set."""
    label, conf = "", 0.5
    m = re.search(r"\{.*\}", text, flags=re.S)
    if m:
        try:
            d = json.loads(m.group(0))
            label = str(d.get("label", "")).strip()
            conf = float(d.get("confidence", 0.5))
        except (json.JSONDecodeError, TypeError, ValueError):
            pass
    if not label:
        label = text.strip().splitlines()[0] if text.strip() else ""
    by_lower = {l.lower(): l for l in labels}
    if label.lower() in by_lower:
        return by_lower[label.lower()], min(max(conf, 0.0), 1.0)
    close = difflib.get_close_matches(label.lower(), list(by_lower), n=1, cutoff=0.6)
    if close:
        return by_lower[close[0]], min(max(conf, 0.0), 1.0) * 0.9
    fallback = "Other" if "Other" in labels else labels[0]
    return fallback, 0.0


def cost_usd(input_tokens: int, output_tokens: int, cfg_llm) -> float | None:
    pin, pout = cfg_llm.get("price_per_mtok_input"), cfg_llm.get("price_per_mtok_output")
    if pin is None or pout is None:
        return None
    return input_tokens / 1e6 * pin + output_tokens / 1e6 * pout
