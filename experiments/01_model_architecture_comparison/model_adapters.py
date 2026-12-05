"""Offline model request adapters for Pilot A; no provider calls are made here."""
from __future__ import annotations

from standard_client import StandardChatCompletionsClient


def request_parameters(model_spec: dict, generation: dict, service_tier: str = "default") -> dict:
    """Return model-specific supported parameters without changing task semantics."""
    effort = model_spec.get("reasoning_effort")
    capable = model_spec.get("reasoning_capable") is True
    if capable and effort != "medium":
        raise ValueError("reasoning_model_must_use_frozen_medium_effort")
    if not capable and effort is not None:
        raise ValueError("non_reasoning_model_must_omit_reasoning_effort")
    if service_tier != "default":
        raise ValueError("pilot_a_budget_requires_explicit_standard_service_tier")
    result = {
        "model": model_spec["api_model_id"],
        "endpoint": "https://api.openai.com/v1/chat/completions",
        "service_tier": "default",
        "max_completion_tokens_sent": False,
        "cost_reserve_output_tokens": model_spec["max_output_tokens_documented"],
        "reasoning_effort": effort if capable else None,
        "temperature": None,
        "response_format": "json_schema_strict",
    }
    return result


def make_client(model_spec: dict, generation: dict, budget_guard, service_tier: str = "default"):
    params = request_parameters(model_spec, generation, service_tier)
    return StandardChatCompletionsClient(
        model=params["model"],
        endpoint=params["endpoint"],
        max_completion_tokens=None,
        cost_reserve_output_tokens=params["cost_reserve_output_tokens"],
        reasoning_effort=params["reasoning_effort"],
        timeout=generation["timeouts_seconds"],
        max_attempts=generation["max_attempts_per_logical_call"],
        budget_guard=budget_guard,
    )
