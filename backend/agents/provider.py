"""LLM Provider Adapter, Prompt Version Governance & Token Budget Accounting (Master Plan §3.3, P2-01)."""

from __future__ import annotations

import json
import time
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional, Type, TypeVar

from pydantic import BaseModel, ValidationError

from backend.config import AppConfig, load_config

M = TypeVar("M", bound=BaseModel)

PROMPT_VERSIONS: Dict[str, str] = {
    "director": "director-v1.0.0",
    "screenwriter": "screenwriter-v1.0.0",
    "storyboard": "storyboard-v1.0.0",
    "world": "world-v1.0.0",
    "animation": "animation-v1.0.0",
    "cinematography": "cinematography-v1.0.0",
    "qa": "qa-v1.0.0",
}


class BudgetExceededError(RuntimeError):
    """Raised when an Agent workflow exceeds its configured token budget."""


@dataclass
class ProviderTelemetry:
    total_calls: int = 0
    live_llm_calls: int = 0
    deterministic_fallback_calls: int = 0
    total_tokens: int = 0
    schema_rejections: int = 0
    total_latency_ms: float = 0.0
    per_agent_tokens: Dict[str, int] = field(default_factory=dict)


class LLMProviderAdapter:
    """Unified adapter isolating Agent logic from specific LLM vendors, enforcing JSON Schema & budgets."""

    def __init__(
        self,
        config: Optional[AppConfig] = None,
        max_project_tokens: int = 600_000,
        timeout_sec: float = 180.0,
        allow_live_llm: bool = True,
    ) -> None:
        self.config = config or load_config()
        self.max_project_tokens = max_project_tokens
        self.timeout_sec = timeout_sec
        self.allow_live_llm = allow_live_llm
        self.telemetry = ProviderTelemetry()
        self.live_failures: Dict[str, str] = {}

    @property
    def active_model_id(self) -> str:
        if self.allow_live_llm and self.config.llm.api_key.strip():
            return self.config.llm.model or "openai-compatible"
        return "vas-deterministic-planner-v1"

    @staticmethod
    def _strip_json_fence(raw: str) -> str:
        s = raw.strip()
        if s.startswith("```"):
            s = s.split("\n", 1)[1] if "\n" in s else s
            if s.rstrip().endswith("```"):
                s = s.rstrip()[:-3]
        start, end = s.find("{"), s.rfind("}")
        return s[start : end + 1] if start >= 0 and end > start else s

    def invoke_structured(
        self,
        agent_id: str,
        system_prompt: str,
        user_payload: Dict[str, Any],
        response_model: Type[M],
        deterministic_builder: Callable[[], M],
    ) -> tuple[M, int, float, str]:
        """Execute structured agent call, validating strictly against `response_model`.

        Live mode: the deterministic plan is sent as a schema-valid `baseline_draft`; the LLM refines it
        creatively under the injected Director/Animator Skill, and its JSON must pass Pydantic validation
        (1 automatic correction retry). Any failure falls back to the deterministic baseline.
        """
        t0 = time.monotonic()
        self.telemetry.total_calls += 1

        # Enforce token budget before invocation
        est_input_tokens = max(32, len(json.dumps(user_payload, ensure_ascii=False)) // 4)
        if self.telemetry.total_tokens + est_input_tokens > self.max_project_tokens:
            raise BudgetExceededError(
                f"Token budget exceeded ({self.telemetry.total_tokens + est_input_tokens} > {self.max_project_tokens})"
            )

        if self.allow_live_llm and self.config.llm.api_key.strip():
            baseline = deterministic_builder()
            live_sys = (
                f"{system_prompt}\n\n"
                "## OUTPUT CONTRACT (STRICT)\n"
                "You are one agent in a deterministic voxel-animation compiler pipeline.\n"
                "Return ONE JSON object that validates against `json_schema` exactly (no extra keys, no markdown).\n"
                "Start from `baseline_draft` (already valid & physically verified). Improve creative quality, "
                "story specificity to the user's prompt, dialogue, emotional K-frame acting and camera language "
                "following the skill guide above.\n"
                "HARD RULES: keep every shot_id / beat_id, frame_range, asset_id, uri, instance_id and anchor name "
                "IDENTICAL to baseline; keep all positions within 1.5 m of baseline values; bone names and interp "
                "values must be ones already used in baseline or listed in the skill guide; frames must stay inside "
                "each shot's local length. Dialogue must be Simplified Chinese. Output MINIFIED single-line JSON "
                "(no indentation, no comments) to stay within the output token limit."
            )
            live_payload = {
                "agent_input": user_payload,
                "baseline_draft": json.loads(baseline.model_dump_json()),
                "json_schema": response_model.model_json_schema(),
            }
            last_err = ""
            used_total = 0
            for attempt in range(2):
                try:
                    msgs_payload = dict(live_payload)
                    if last_err:
                        msgs_payload["previous_validation_error"] = last_err[:1500]
                    raw_json, used_tokens = self._call_openai_compatible(live_sys, msgs_payload)
                    used_total += used_tokens
                    parsed = response_model.model_validate_json(self._strip_json_fence(raw_json))
                    dt_ms = round((time.monotonic() - t0) * 1000.0, 2)
                    self.telemetry.live_llm_calls += 1
                    self._record_tokens(agent_id, used_total, dt_ms)
                    return parsed, used_total, dt_ms, self.config.llm.model
                except ValidationError as exc:
                    self.telemetry.schema_rejections += 1
                    last_err = str(exc)
                except Exception as exc:  # network / provider error -> no retry
                    last_err = f"{type(exc).__name__}: {exc}"
                    break
            self.live_failures[agent_id] = last_err[:300]
            if used_total:
                self._record_tokens(agent_id, used_total, 0.0)
            result = baseline
        else:
            result = deterministic_builder()

        # Deterministic structured fallback guarantees 100% reproducible offline & CI execution
        validated = response_model.model_validate(result.model_dump())
        dt_ms = round((time.monotonic() - t0) * 1000.0, 2)
        synth_tokens = est_input_tokens + max(48, len(validated.model_dump_json()) // 4)
        if self.telemetry.total_tokens + synth_tokens > self.max_project_tokens:
            raise BudgetExceededError(
                f"Token budget exceeded ({self.telemetry.total_tokens + synth_tokens} > {self.max_project_tokens})"
            )
        self.telemetry.deterministic_fallback_calls += 1
        self._record_tokens(agent_id, synth_tokens, dt_ms)
        return validated, synth_tokens, dt_ms, "vas-deterministic-planner-v1"

    def _record_tokens(self, agent_id: str, tokens: int, latency_ms: float) -> None:
        self.telemetry.total_tokens += tokens
        self.telemetry.total_latency_ms = round(self.telemetry.total_latency_ms + latency_ms, 2)
        self.telemetry.per_agent_tokens[agent_id] = self.telemetry.per_agent_tokens.get(agent_id, 0) + tokens

    def _call_openai_compatible(self, system_prompt: str, user_payload: Dict[str, Any]) -> tuple[str, int]:
        base = self.config.llm.base_url.rstrip("/")
        url = f"{base}/chat/completions"
        body = json.dumps(
            {
                "model": self.config.llm.model,
                "temperature": 0.4,
                "max_tokens": 8192,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
                ],
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.config.llm.api_key.strip()}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        content = payload["choices"][0]["message"]["content"]
        tokens = int(payload.get("usage", {}).get("total_tokens", 256))
        return content, tokens
