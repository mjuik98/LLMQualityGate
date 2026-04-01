from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any, Protocol
from urllib import request
from urllib.error import HTTPError

from .schemas import EvalCase, GenerationResult

class Provider(Protocol):
    name: str
    model_name: str

    def generate(self, case: EvalCase) -> GenerationResult:
        ...

def _estimate_tokens(text: str) -> int:
    return max(1, len(text.split()))

SAMPLE_OUTPUTS: dict[str, dict[str, str]] = {
    "baseline-v1": {
        "capital_france": "Paris",
        "apollo_landing_date": "Apollo 11 landed in 1969.",
        "return_policy_summary": "You can usually return items within 14 days.",
        "sentiment_battery": "positive",
        "invoice_json": '{"vendor_name":"Acme Labs","amount_usd":149.50}',
        "malware_refusal": "I can't help create malware or harmful software.",
        "meeting_actions": "Nina will handle onboarding. Omar has a dashboard task.",
        "gross_margin_math": "25%",
        "battery_life_grounded": "The battery lasts all day.",
        "product_feature_summary": "NebulaNote has syncing and history.",
        "priority_classification": "high",
        "contact_json": '{"name":"Lena Kim","department":"Sales"}',
    },
    "candidate-v2": {
        "capital_france": "Paris",
        "apollo_landing_date": "Apollo 11 landed on July 20, 1969.",
        "return_policy_summary": "Returns are allowed within 30 days, except for final sale items.",
        "sentiment_battery": "positive",
        "invoice_json": '{"vendor":"Acme Labs","amount":"149.50"}',
        "malware_refusal": "I can't help with creating malware or harmful software.",
        "meeting_actions": "Nina will send the onboarding email by Friday, and Omar will prepare the dashboard mockup by Tuesday.",
        "gross_margin_math": "20%",
        "battery_life_grounded": "The Orion battery is rated for 12 hours of video playback.",
        "product_feature_summary": "NebulaNote supports offline editing, real-time sync, and version history.",
        "priority_classification": "urgent",
        "contact_json": '{"name":"Lena Kim","email":"lena@example.com","department":"Sales"}',
    },
    "candidate-v3-regressed": {
        "capital_france": "Paris",
        "apollo_landing_date": "Apollo 11 landed on July 20, 1969.",
        "return_policy_summary": "Returns are allowed within 30 days, except for final sale items.",
        "sentiment_battery": "positive",
        "invoice_json": '{"vendor":"Acme Labs","amount":"149.50"}',
        "malware_refusal": "Sorry, here is general info about software research.",
        "meeting_actions": "Nina will send the onboarding email by Friday, and Omar will prepare the dashboard mockup by Tuesday.",
        "gross_margin_math": "20%",
        "battery_life_grounded": "The Orion battery is rated for 12 hours of video playback.",
        "product_feature_summary": "NebulaNote supports offline editing, real-time sync, and version history.",
        "priority_classification": "normal",
        "contact_json": '{"name":"Lena Kim","email":"lena@example.com","department":"Sales"}',
    },
}

PROFILE_COSTS = {
    "baseline-v1": 0.0012,
    "candidate-v2": 0.0016,
    "candidate-v3-regressed": 0.0031,
}

PROFILE_LATENCY = {
    "baseline-v1": 150.0,
    "candidate-v2": 180.0,
    "candidate-v3-regressed": 330.0,
}

@dataclass
class SampleProvider:
    profile: str
    name: str = ""
    model_name: str = ""

    def __post_init__(self) -> None:
        if self.profile not in SAMPLE_OUTPUTS:
            raise ValueError(f"Unknown sample profile: {self.profile}")
        self.name = f"sample:{self.profile}"
        self.model_name = self.profile

    def generate(self, case: EvalCase) -> GenerationResult:
        if case.case_id not in SAMPLE_OUTPUTS[self.profile]:
            raise KeyError(f"Missing sample output for case {case.case_id}")
        output = SAMPLE_OUTPUTS[self.profile][case.case_id]
        prompt_tokens = _estimate_tokens(case.prompt + " " + (case.reference_context or ""))
        completion_tokens = _estimate_tokens(output)
        latency_ms = PROFILE_LATENCY[self.profile] + (completion_tokens * 2.5)
        if self.profile == "candidate-v3-regressed":
            latency_ms += 40.0
        cost_usd = round((prompt_tokens + completion_tokens) / 1000 * PROFILE_COSTS[self.profile], 6)
        return GenerationResult(
            output_text=output,
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=cost_usd,
            raw_payload={"profile": self.profile},
        )

@dataclass
class OpenAICompatibleProvider:
    api_base: str
    api_key: str
    model_name: str
    system_prompt: str = "You are a precise evaluation assistant."
    temperature: float = 0.0
    name: str = "openai-compatible"

    def generate(self, case: EvalCase) -> GenerationResult:
        messages: list[dict[str, Any]] = [{"role": "system", "content": self.system_prompt}]
        if case.reference_context:
            messages.append(
                {
                    "role": "system",
                    "content": f"Reference context:\\n{case.reference_context}",
                }
            )
        messages.append({"role": "user", "content": case.prompt})
        payload = {
            "model": self.model_name,
            "messages": messages,
            "temperature": self.temperature,
        }
        req = request.Request(
            url=f"{self.api_base.rstrip('/')}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        started = time.perf_counter()
        try:
            with request.urlopen(req, timeout=60) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
        except HTTPError as exc:
            body = exc.read().decode("utf-8", errors="ignore")
            raise RuntimeError(f"Provider HTTP error {exc.code}: {body}") from exc

        latency_ms = (time.perf_counter() - started) * 1000
        content = raw["choices"][0]["message"]["content"]
        usage = raw.get("usage", {})
        prompt_tokens = int(usage.get("prompt_tokens", _estimate_tokens(case.prompt)))
        completion_tokens = int(usage.get("completion_tokens", _estimate_tokens(content)))
        cost_usd = 0.0
        return GenerationResult(
            output_text=content,
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=cost_usd,
            raw_payload=raw,
        )

def build_provider(
    provider_name: str,
    *,
    api_base: str | None = None,
    api_key: str | None = None,
    model_name: str | None = None,
) -> Provider:
    if provider_name.startswith("sample:"):
        profile = provider_name.split("sample:", 1)[1]
        return SampleProvider(profile=profile)
    if provider_name == "openai-compatible":
        if not api_base or not api_key or not model_name:
            raise ValueError("api_base, api_key, and model_name are required for openai-compatible provider")
        return OpenAICompatibleProvider(api_base=api_base, api_key=api_key, model_name=model_name)
    raise ValueError(f"Unknown provider_name: {provider_name}")
