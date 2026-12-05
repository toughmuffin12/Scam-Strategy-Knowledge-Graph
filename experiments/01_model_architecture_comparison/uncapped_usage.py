"""Cost/usage ledger with no cumulative dollar or HTTP-attempt ceiling."""
from __future__ import annotations
import json, math, os, pathlib
from sskg_construction.llm_client import LLMCallError


class UncappedUsageLedger:
    """Track usage and unknown reserves without enforcing spend/request ceilings."""
    def __init__(self, input_usd_per_million: float, output_usd_per_million: float,
                 state_path: pathlib.Path | None = None, *, cached_input_usd_per_million: float | None = None,
                 cache_write_30m_usd_per_million: float | None = None):
        cached = input_usd_per_million if cached_input_usd_per_million is None else cached_input_usd_per_million
        write = input_usd_per_million if cache_write_30m_usd_per_million is None else cache_write_30m_usd_per_million
        if any(not math.isfinite(x) or x < 0 for x in (input_usd_per_million, output_usd_per_million, cached, write)):
            raise ValueError("prices_must_be_finite_nonnegative")
        self.input_rate = float(input_usd_per_million)
        self.cached_input_rate = float(cached)
        self.cache_write_30m_rate = float(write)
        self.output_rate = float(output_usd_per_million)
        self.state_path = pathlib.Path(state_path) if state_path else None
        self.attempts = 0
        self.actual_usd = 0.0
        self.reserved_usd = 0.0
        self.unknown_attempts = 0
        if self.state_path and self.state_path.exists():
            old = json.loads(self.state_path.read_text(encoding="utf-8"))
            if old.get("budget_mode") != "uncapped_usage_accounting_only":
                raise ValueError("existing_state_is_not_uncapped_mode")
            self.attempts = int(old["attempts"])
            self.actual_usd = float(old["actual_cost_usd"])
            self.reserved_usd = float(old["reserved_unknown_cost_usd"])
            self.unknown_attempts = int(old["unknown_usage_attempts"])

    def reserve_attempt(self, input_bytes: int, max_output_tokens: int) -> float:
        if input_bytes < 0 or max_output_tokens < 0:
            raise ValueError("invalid_request_size")
        # This amount is reported as an estimate only; no limit check is performed.
        worst_input_rate = max(self.input_rate, self.cached_input_rate, self.cache_write_30m_rate)
        estimate = (input_bytes * worst_input_rate + max_output_tokens * self.output_rate) / 1_000_000
        self.attempts += 1
        self.reserved_usd += estimate
        self._persist()
        return estimate

    def settle(self, reserve: float, usage: dict | None) -> None:
        if not usage or not isinstance(usage.get("prompt_tokens"), int) or not isinstance(usage.get("completion_tokens"), int):
            self.unknown_attempts += 1
            self._persist()
            return
        self.reserved_usd = max(0.0, self.reserved_usd - reserve)
        prompt_details = usage.get("prompt_tokens_details") or {}
        cached_tokens = prompt_details.get("cached_tokens", 0)
        cache_write_tokens = prompt_details.get("cache_write_tokens", 0)
        if not isinstance(cached_tokens, int) or cached_tokens < 0:
            cached_tokens = 0
        if not isinstance(cache_write_tokens, int) or cache_write_tokens < 0:
            cache_write_tokens = 0
        categorized = cached_tokens + cache_write_tokens
        if categorized > usage["prompt_tokens"]:
            self.unknown_attempts += 1
            self._persist()
            return
        ordinary_tokens = usage["prompt_tokens"] - categorized
        input_cost = (ordinary_tokens * self.input_rate + cached_tokens * self.cached_input_rate +
                      cache_write_tokens * self.cache_write_30m_rate)
        self.actual_usd += (input_cost + usage["completion_tokens"] * self.output_rate) / 1_000_000
        self._persist()

    def _persist(self):
        if self.state_path:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.state_path.with_suffix(self.state_path.suffix + ".tmp")
            tmp.write_text(json.dumps(self.snapshot(), indent=2) + "\n", encoding="utf-8")
            os.replace(tmp, self.state_path)

    def snapshot(self) -> dict:
        return {"budget_mode": "uncapped_usage_accounting_only", "spend_ceiling_usd": None,
            "http_attempt_ceiling": None, "attempts": self.attempts,
            "actual_cost_usd": round(self.actual_usd, 8),
            "reserved_unknown_cost_usd": round(self.reserved_usd, 8),
            "unknown_usage_attempts": self.unknown_attempts,
            "prices_usd_per_million_tokens": {"input": self.input_rate,
                "cached_input": self.cached_input_rate,
                "cache_write_30m": self.cache_write_30m_rate,
                "output": self.output_rate},
            "cache_write_duration_assumption": "30m default; no extended retention request is sent"}
