"""Small audited Chat Completions client; never logs credentials."""
from __future__ import annotations
import hashlib, json, os, pathlib, time, math
from datetime import datetime, timezone
import httpx
from .schema_io import bundle_schema, provider_strict_schema, normalize_provider_nulls
from jsonschema import Draft202012Validator


class LLMCallError(RuntimeError):
    def __init__(self, status: str, detail: str, usage: dict | None = None):
        super().__init__(f"{status}: {detail}")
        self.status, self.usage = status, usage


class BudgetGuard:
    """Optional explicit approval guard; reserves a conservative per-attempt upper bound."""
    def __init__(self, max_spend_usd: float, max_request_attempts: int,
                 input_usd_per_million: float, output_usd_per_million: float,
                 state_path: pathlib.Path | None = None):
        if not math.isfinite(max_spend_usd) or max_spend_usd <= 0 or isinstance(max_request_attempts, bool) or not isinstance(max_request_attempts, int) or max_request_attempts < 1:
            raise ValueError("BudgetGuard requires positive approved spend and attempt limits")
        if any(not math.isfinite(x) or x < 0 for x in (input_usd_per_million, output_usd_per_million)):
            raise ValueError("Prices must be finite non-negative values")
        self.max_spend_usd = max_spend_usd; self.max_request_attempts = max_request_attempts
        self.input_rate = input_usd_per_million; self.output_rate = output_usd_per_million
        self.state_path = pathlib.Path(state_path) if state_path else None
        self.attempts = 0; self.actual_usd = 0.0; self.reserved_usd = 0.0; self.unknown_attempts = 0
        if self.state_path and self.state_path.exists():
            old=json.loads(self.state_path.read_text(encoding="utf-8"))
            if old.get("approved_max_spend_usd") != max_spend_usd or old.get("approved_max_request_attempts") != max_request_attempts:
                raise ValueError("approval_budget_state_mismatch")
            self.attempts=int(old["attempts"]); self.actual_usd=float(old["actual_cost_usd"])
            self.reserved_usd=float(old["reserved_unknown_cost_usd"]); self.unknown_attempts=int(old["unknown_usage_attempts"])

    def reserve_attempt(self, input_bytes: int, max_output_tokens: int) -> float:
        if self.attempts + 1 > self.max_request_attempts:
            raise LLMCallError("approved_attempt_limit", "No approved request attempts remain")
        # UTF-8 byte count is a conservative token upper bound for the serialized request.
        reserve = (input_bytes*self.input_rate + max_output_tokens*self.output_rate) / 1_000_000
        if self.actual_usd + self.reserved_usd + reserve > self.max_spend_usd:
            raise LLMCallError("approved_spend_limit", "Next request reservation exceeds approved spend")
        self.attempts += 1; self.reserved_usd += reserve; self._persist()
        return reserve

    def settle(self, reserve: float, usage: dict | None) -> None:
        if not usage or not isinstance(usage.get("prompt_tokens"), int) or not isinstance(usage.get("completion_tokens"), int):
            self.unknown_attempts += 1
            self._persist()
            return
        self.reserved_usd = max(0.0, self.reserved_usd - reserve)
        self.actual_usd += (usage["prompt_tokens"]*self.input_rate + usage["completion_tokens"]*self.output_rate)/1_000_000
        self._persist()

    def _persist(self):
        if self.state_path:
            self.state_path.parent.mkdir(parents=True,exist_ok=True)
            tmp=self.state_path.with_suffix(self.state_path.suffix+".tmp")
            tmp.write_text(json.dumps(self.snapshot(),indent=2)+"\n",encoding="utf-8")
            os.replace(tmp,self.state_path)

    def snapshot(self) -> dict:
        return {"approved_max_spend_usd": self.max_spend_usd, "approved_max_request_attempts": self.max_request_attempts,
                "attempts": self.attempts, "actual_cost_usd": round(self.actual_usd, 8),
                "reserved_unknown_cost_usd": round(self.reserved_usd, 8), "unknown_usage_attempts": self.unknown_attempts}


class ChatCompletionsClient:
    def __init__(self, model: str, max_tokens: int | None = None, timeout: dict | None = None,
                 max_attempts: int = 2, temperature: float | None = None,
                 endpoint: str = "https://api.openai.com/v1/chat/completions", budget_guard: BudgetGuard | None = None,
                 max_completion_tokens: int | None = None, reasoning_effort: str | None = None):
        if not model:
            raise ValueError("An explicit model identifier is required")
        if max_attempts < 1 or max_attempts > 3:
            raise ValueError("max_attempts must be between 1 and 3")
        if max_tokens is not None and max_completion_tokens is not None:
            raise ValueError("Specify only one completion-token parameter")
        if max_completion_tokens is not None:
            token_parameter, output_limit = "max_completion_tokens", max_completion_tokens
        elif max_tokens is not None:
            # Kept solely for the separately frozen Pilot B configuration.
            token_parameter, output_limit = "max_tokens", max_tokens
        else:
            token_parameter, output_limit = "max_completion_tokens", 8192
        if isinstance(output_limit, bool) or not isinstance(output_limit, int) or output_limit < 1:
            raise ValueError("Completion token limit must be a positive integer")
        if reasoning_effort is not None and reasoning_effort not in {"low", "medium", "high", "xhigh", "max", "minimal", "none"}:
            raise ValueError("Unsupported reasoning_effort value")
        self.model, self.output_limit, self.token_parameter, self.max_attempts = model, output_limit, token_parameter, max_attempts
        self.timeout = timeout or {"connect": 10, "read": 180, "write": 60, "pool": 60}
        self.temperature, self.endpoint, self.reasoning_effort = temperature, endpoint, reasoning_effort
        self.budget_guard = budget_guard

    def complete_json(self, *, system: str, user: str, schema_dir: pathlib.Path,
                      schema_file: str, schema_name: str, output_dir: pathlib.Path) -> dict:
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            raise LLMCallError("credentials_missing", "OPENAI_API_KEY is not set")
        output_dir = pathlib.Path(output_dir); output_dir.mkdir(parents=True, exist_ok=True)
        internal_schema = bundle_schema(schema_dir, schema_file)
        # Validate compiler output against the source schema and strict provider subset
        # before a request is serialized or sent.
        schema = provider_strict_schema(schema_dir, schema_file)
        body = {"model": self.model, self.token_parameter: self.output_limit,
                "response_format": {"type": "json_schema", "json_schema": {"name": schema_name, "strict": True, "schema": schema}},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        if self.reasoning_effort is not None:
            body["reasoning_effort"] = self.reasoning_effort
        if self.temperature is not None:
            body["temperature"] = self.temperature
        body_bytes = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        (output_dir / "request.json").write_bytes(body_bytes)
        (output_dir / "request_sha256.txt").write_text(hashlib.sha256(body_bytes).hexdigest()+"\n", encoding="ascii")
        ledger = output_dir / "request_ledger.jsonl"
        timeout = httpx.Timeout(connect=self.timeout["connect"], read=self.timeout["read"], write=self.timeout["write"], pool=self.timeout["pool"])
        for attempt in range(1, self.max_attempts + 1):
            row = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "attempt": attempt,
                   "requested_model": self.model, "request_sha256": hashlib.sha256(body_bytes).hexdigest(),
                   "request_parameters": {self.token_parameter: self.output_limit,
                       "reasoning_effort": self.reasoning_effort,
                       "temperature": self.temperature,
                       "response_format": "json_schema_strict"}}
            try:
                reserve = self.budget_guard.reserve_attempt(len(body_bytes), self.output_limit) if self.budget_guard else 0.0
                with httpx.Client(timeout=timeout, follow_redirects=False) as client:
                    response = client.post(self.endpoint, content=body_bytes,
                        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                if self.budget_guard: self.budget_guard.settle(reserve, None)
                row.update({"status": "unknown_after_transport_failure", "exception_type": type(exc).__name__, "usage": "unknown"})
                _append_line(ledger, row)
                raise LLMCallError(row["status"], type(exc).__name__) from exc
            raw = response.content
            (output_dir / f"attempt_{attempt:02d}_response.bin").write_bytes(raw)
            try: envelope = response.json()
            except Exception: envelope = {}
            choices = envelope.get("choices", [])
            usage = envelope.get("usage")
            row.update({"http_status": response.status_code, "response_sha256": hashlib.sha256(raw).hexdigest(),
                        "returned_model": envelope.get("model"), "usage": usage,
                        "finish_reason": choices[0].get("finish_reason") if choices else None})
            if self.budget_guard: self.budget_guard.settle(reserve, usage)
            if response.status_code in {429, 500, 502, 503, 504} and attempt < self.max_attempts:
                row["status"] = "transient_retry"
                _append_line(ledger, row); time.sleep(min(2 ** attempt, 4)); continue
            if not response.is_success:
                row["status"] = "http_failure"; _append_line(ledger, row)
                raise LLMCallError(row["status"], f"HTTP {response.status_code}", usage)
            content = choices[0].get("message", {}).get("content") if choices else None
            if not isinstance(content, str):
                row["status"] = "missing_content"; _append_line(ledger, row)
                raise LLMCallError(row["status"], "Response did not contain message content", usage)
            (output_dir / "raw_model_response.txt").write_text(content, encoding="utf-8")
            row.update({"status": "response_received", "content_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest()})
            _append_line(ledger, row)
            if row["finish_reason"] == "length":
                raise LLMCallError("truncated", "finish_reason=length; no automatic prompt retry", usage)
            try: parsed = json.loads(content)
            except json.JSONDecodeError as exc:
                raise LLMCallError("invalid_json", str(exc), usage) from exc
            parsed=normalize_provider_nulls(parsed,internal_schema)
            errs=list(Draft202012Validator(internal_schema).iter_errors(parsed))
            if errs: raise LLMCallError("internal_schema_invalid", "; ".join(e.message for e in errs[:5]), usage)
            (output_dir / "parsed.json").write_text(json.dumps(parsed, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
            return {"payload": parsed, "envelope": envelope, "usage": usage, "request": body,
                    "response_sha256": hashlib.sha256(raw).hexdigest(), "attempt": attempt}
        raise LLMCallError("attempts_exhausted", "No successful attempt")


def _append_line(path: pathlib.Path, row: dict) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, ensure_ascii=False)+"\n"); f.flush(); os.fsync(f.fileno())
