"""Isolated Chat Completions adapter that explicitly pins Standard processing."""
from __future__ import annotations
import hashlib, json, os, pathlib, time
from datetime import datetime, timezone
import httpx
from jsonschema import Draft202012Validator
from sskg_construction.llm_client import BudgetGuard, LLMCallError, _append_line
from sskg_construction.schema_io import bundle_schema, normalize_provider_nulls, provider_strict_schema


class StandardChatCompletionsClient:
    """Same Stage 1 wire contract as the frozen client, with service_tier=default."""
    def __init__(self, *, model: str, max_completion_tokens: int | None, cost_reserve_output_tokens: int,
                 reasoning_effort: str | None, timeout: dict, max_attempts: int, budget_guard: BudgetGuard | None,
                 endpoint: str = "https://api.openai.com/v1/chat/completions"):
        if not model or (max_completion_tokens is not None and
                         (isinstance(max_completion_tokens, bool) or not isinstance(max_completion_tokens, int) or max_completion_tokens < 1)):
            raise ValueError("invalid_model_or_completion_limit")
        if isinstance(cost_reserve_output_tokens, bool) or not isinstance(cost_reserve_output_tokens, int) or cost_reserve_output_tokens < 1:
            raise ValueError("invalid_cost_reserve_output_tokens")
        if not 1 <= max_attempts <= 3:
            raise ValueError("max_attempts_must_be_1_to_3")
        if reasoning_effort is not None and reasoning_effort not in {"medium"}:
            raise ValueError("pilot_a_reasoning_effort_must_be_medium_or_omitted")
        self.model = model
        self.output_limit = max_completion_tokens
        self.cost_reserve_output_tokens = cost_reserve_output_tokens
        self.reasoning_effort = reasoning_effort
        self.timeout = timeout
        self.max_attempts = max_attempts
        self.budget_guard = budget_guard
        self.endpoint = endpoint
        self.service_tier = "default"

    def serialize_request(self, *, system: str, user: str, schema_dir: pathlib.Path,
                          schema_file: str, schema_name: str) -> tuple[dict, dict]:
        internal_schema = bundle_schema(schema_dir, schema_file)
        strict_schema = provider_strict_schema(schema_dir, schema_file)
        body = {
            "model": self.model,
            "service_tier": self.service_tier,
            "response_format": {"type": "json_schema", "json_schema": {
                "name": schema_name, "strict": True, "schema": strict_schema}},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        if self.output_limit is not None:
            body["max_completion_tokens"] = self.output_limit
        if "max_completion_tokens" in body or "max_tokens" in body:
            raise ValueError("output_token_limit_must_be_omitted_in_v1_2")
        if self.reasoning_effort is not None:
            body["reasoning_effort"] = self.reasoning_effort
        return body, internal_schema

    def complete_json(self, *, system: str, user: str, schema_dir: pathlib.Path,
                      schema_file: str, schema_name: str, output_dir: pathlib.Path) -> dict:
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            raise LLMCallError("credentials_missing", "OPENAI_API_KEY is not set")
        output_dir = pathlib.Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        body, internal_schema = self.serialize_request(system=system, user=user, schema_dir=schema_dir,
            schema_file=schema_file, schema_name=schema_name)
        body_bytes = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        request_hash = hashlib.sha256(body_bytes).hexdigest()
        (output_dir / "request.json").write_bytes(body_bytes)
        (output_dir / "request_sha256.txt").write_text(request_hash + "\n", encoding="ascii")
        ledger = output_dir / "request_ledger.jsonl"
        timeout = httpx.Timeout(connect=self.timeout["connect"], read=self.timeout["read"],
                                write=self.timeout["write"], pool=self.timeout["pool"])
        for attempt in range(1, self.max_attempts + 1):
            reserve = 0.0
            row = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "attempt": attempt,
                "requested_model": self.model, "request_sha256": request_hash,
                "request_parameters": {"max_completion_tokens": self.output_limit,
                    "max_completion_tokens_sent": False,
                    "cost_reserve_output_tokens_documented_only": self.cost_reserve_output_tokens,
                    "reasoning_effort": self.reasoning_effort, "temperature": None, "top_p": None,
                    "response_format": "json_schema_strict", "service_tier": self.service_tier}}
            try:
                if self.budget_guard:
                    reserve = self.budget_guard.reserve_attempt(len(body_bytes), self.cost_reserve_output_tokens)
                with httpx.Client(timeout=timeout, follow_redirects=False) as client:
                    response = client.post(self.endpoint, content=body_bytes,
                        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                if self.budget_guard:
                    self.budget_guard.settle(reserve, None)
                row.update({"status": "unknown_after_transport_failure", "exception_type": type(exc).__name__, "usage": "unknown"})
                _append_line(ledger, row)
                raise LLMCallError(row["status"], type(exc).__name__) from exc
            raw = response.content
            (output_dir / f"attempt_{attempt:02d}_response.bin").write_bytes(raw)
            try:
                envelope = response.json()
            except Exception:
                envelope = {}
            choices = envelope.get("choices", [])
            usage = envelope.get("usage")
            row.update({"http_status": response.status_code, "response_sha256": hashlib.sha256(raw).hexdigest(),
                "returned_model": envelope.get("model"), "returned_service_tier": envelope.get("service_tier"),
                "usage": usage, "finish_reason": choices[0].get("finish_reason") if choices else None})
            if self.budget_guard:
                self.budget_guard.settle(reserve, usage)
            if response.status_code in {429, 500, 502, 503, 504} and attempt < self.max_attempts:
                row["status"] = "transient_retry"
                _append_line(ledger, row)
                time.sleep(min(2 ** attempt, 4))
                continue
            if not response.is_success:
                row["status"] = "http_failure"
                _append_line(ledger, row)
                raise LLMCallError(row["status"], f"HTTP {response.status_code}", usage)
            if envelope.get("service_tier") != "default":
                row["status"] = "unexpected_service_tier"
                _append_line(ledger, row)
                raise LLMCallError("unexpected_service_tier", f"Expected default; received {envelope.get('service_tier')!r}", usage)
            content = choices[0].get("message", {}).get("content") if choices else None
            if not isinstance(content, str):
                row["status"] = "missing_content"
                _append_line(ledger, row)
                raise LLMCallError(row["status"], "Response did not contain message content", usage)
            (output_dir / "raw_model_response.txt").write_text(content, encoding="utf-8")
            row.update({"status": "response_received", "content_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest()})
            _append_line(ledger, row)
            if row["finish_reason"] == "length":
                raise LLMCallError("truncated", "finish_reason=length; no automatic prompt retry", usage)
            try:
                parsed = json.loads(content)
            except json.JSONDecodeError as exc:
                raise LLMCallError("invalid_json", str(exc), usage) from exc
            parsed = normalize_provider_nulls(parsed, internal_schema)
            errors = list(Draft202012Validator(internal_schema).iter_errors(parsed))
            if errors:
                raise LLMCallError("internal_schema_invalid", "; ".join(e.message for e in errors[:5]), usage)
            (output_dir / "parsed.json").write_text(json.dumps(parsed, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            return {"payload": parsed, "envelope": envelope, "usage": usage, "request": body,
                    "response_sha256": hashlib.sha256(raw).hexdigest(), "attempt": attempt}
        raise LLMCallError("attempts_exhausted", "No successful attempt")
