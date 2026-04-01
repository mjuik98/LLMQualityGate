from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

@dataclass
class EvalCase:
    case_id: str
    prompt: str
    reference_answer: str
    task_type: str = "qa"
    tags: list[str] = field(default_factory=list)
    reference_context: str | None = None
    required_terms: list[str] = field(default_factory=list)
    expected_json_keys: list[str] = field(default_factory=list)
    pass_thresholds: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

@dataclass
class GenerationResult:
    output_text: str
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    raw_payload: dict[str, Any] = field(default_factory=dict)

@dataclass
class CaseEvaluation:
    case: EvalCase
    result: GenerationResult
    metrics: dict[str, float | None]
    passed: bool

@dataclass
class RunSummary:
    run_id: int
    run_name: str
    provider_name: str
    model_name: str
    dataset_name: str
    created_at: str
    schema_version: str
    config: dict[str, Any]
    summary_metrics: dict[str, float]
