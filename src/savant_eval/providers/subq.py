"""Production SubQ Savant 1.4 provider with 4M-context guardrails, caching, and Files API fallback."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import time
from collections import deque
from pathlib import Path
from typing import Any

import httpx
from openai import APIStatusError, APITimeoutError, OpenAI, RateLimitError

from savant_eval.config import (
    MAX_SAVANT_CONTEXT_TOKENS,
    EvalCase,
    ReasoningEffort,
    UsageMetrics,
)
from savant_eval.providers.base import (
    SUBQ_SAVANT_14_PRICING,
    BaseProvider,
    ModelPricing,
    ProviderResponse,
)
from savant_eval.token_utils import estimate_payload_bytes, fast_estimate_tokens

DEFAULT_SUBQ_BASE_URL = "https://api.subq.ai/v1"


class SlidingWindowTokenLimiter:
    """Paces ultra-long-context requests to stay within SubQ's 5M input TPM limit."""

    def __init__(self, tpm_limit: int = 4_800_000, window_sec: float = 60.0) -> None:
        self.tpm_limit = tpm_limit
        self.window_sec = window_sec
        self._events: deque[tuple[float, int]] = deque()

    def _prune(self, now: float) -> None:
        cutoff = now - self.window_sec
        while self._events and self._events[0][0] < cutoff:
            self._events.popleft()

    def wait_if_needed(self, estimated_tokens: int) -> float:
        """Sleep if adding `estimated_tokens` would exceed the sliding-window TPM budget."""
        if self.tpm_limit <= 0 or estimated_tokens >= self.tpm_limit:
            return 0.0
        slept = 0.0
        while True:
            now = time.monotonic()
            self._prune(now)
            used = sum(tok for _, tok in self._events)
            if used + estimated_tokens <= self.tpm_limit or not self._events:
                return slept
            oldest_ts = self._events[0][0]
            delay = max(0.25, (oldest_ts + self.window_sec) - now + 0.5)
            time.sleep(delay)
            slept += delay

    def record(self, actual_tokens: int) -> None:
        self._events.append((time.monotonic(), max(0, actual_tokens)))


class SubQProvider(BaseProvider):
    """OpenAI-compatible client tailored specifically for SubQ Savant 1.4.

    Enforces all SubQ API constraints:
    - Never passes temperature != 1 (omits temperature by default).
    - Requires reasoning_effort in {"low", "high", "max"} (never "none").
    - Never mixes tools and response_format in a single call.
    - Encodes images as base64 data URIs (image URLs return 400).
    - Supports prompt caching via `prompt_cache_key` + `x-session-id`.
    - Automatically falls back to SubQ Files API + Responses API when inline payload > 22 MiB.
    """

    name = "subq"
    pricing: ModelPricing = SUBQ_SAVANT_14_PRICING

    def __init__(
        self,
        model: str = "subq-savant-1.4",
        api_key: str | None = None,
        base_url: str | None = None,
        api_mode: str = "chat_completions",
        tpm_input_limit: int = 4_800_000,
        inline_payload_limit_bytes: int = 22 * 1024 * 1024,
        timeout_sec: float = 900.0,
        max_retries: int = 4,
    ) -> None:
        resolved_key = api_key or os.environ.get("SUBQ_API_KEY")
        if not resolved_key:
            raise RuntimeError(
                "SUBQ_API_KEY is not set. Export SUBQ_API_KEY or run with `--mock` for dry-run."
            )
        self.model = model
        self.base_url = base_url or os.environ.get("SUBQ_BASE_URL", DEFAULT_SUBQ_BASE_URL)
        self.api_mode = api_mode
        self.inline_payload_limit_bytes = inline_payload_limit_bytes
        self.max_retries = max_retries
        self._limiter = SlidingWindowTokenLimiter(tpm_limit=tpm_input_limit)
        self._file_id_cache: dict[str, str] = {}

        # Long read timeout (15 min) because 3.9M-token prefill + max reasoning can take minutes
        http_client = httpx.Client(
            timeout=httpx.Timeout(connect=30.0, read=timeout_sec, write=300.0, pool=30.0)
        )
        self.client = OpenAI(
            base_url=self.base_url,
            api_key=resolved_key,
            http_client=http_client,
            max_retries=0,  # We implement our own token-aware exponential backoff
        )

    def _upload_bytes_cached(self, data: bytes, filename: str, mime_type: str) -> str:
        digest = hashlib.sha256(data).hexdigest()
        if digest in self._file_id_cache:
            return self._file_id_cache[digest]
        bio = io.BytesIO(data)
        bio.name = filename
        uploaded = self.client.files.create(
            file=(filename, bio, mime_type),
            purpose="user_data",
        )
        self._file_id_cache[digest] = uploaded.id
        return uploaded.id

    def _upload_file_cached(self, path: Path, mime_type: str) -> str:
        raw = path.read_bytes()
        return self._upload_bytes_cached(raw, path.name, mime_type)

    def _build_chat_messages(self, case: EvalCase) -> tuple[list[dict[str, Any]], bool]:
        """Build OpenAI Chat Completions messages; return (messages, used_files_api)."""
        used_files_api = False
        if not case.attachments:
            messages: list[dict[str, Any]] = [
                {"role": "system", "content": case.system_prompt},
                {"role": "user", "content": case.user_prompt},
            ]
            return messages, used_files_api

        parts: list[dict[str, Any]] = []
        for att in case.attachments:
            raw = att.path.read_bytes()
            if att.kind == "image":
                b64 = base64.b64encode(raw).decode("ascii")
                parts.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{att.mime_type};base64,{b64}"},
                    }
                )
            elif att.kind in ("pdf", "file"):
                if att.prefer_files_api or len(raw) > 8 * 1024 * 1024:
                    file_id = self._upload_file_cached(att.path, att.mime_type)
                    used_files_api = True
                    parts.append({"type": "file", "file": {"file_id": file_id}})
                else:
                    b64 = base64.b64encode(raw).decode("ascii")
                    parts.append(
                        {
                            "type": "file",
                            "file": {
                                "filename": att.path.name,
                                "file_data": f"data:{att.mime_type};base64,{b64}",
                            },
                        }
                    )

        parts.append({"type": "text", "text": case.user_prompt})
        messages = [
            {"role": "system", "content": case.system_prompt},
            {"role": "user", "content": parts},
        ]
        return messages, used_files_api

    def _extract_usage(
        self,
        raw_usage: Any,
        ttft_sec: float,
        total_sec: float,
        payload_bytes: int,
        used_files_api: bool,
    ) -> UsageMetrics:
        prompt_tokens = int(
            getattr(raw_usage, "prompt_tokens", None)
            or getattr(raw_usage, "input_tokens", None)
            or 0
        )
        completion_tokens = int(
            getattr(raw_usage, "completion_tokens", None)
            or getattr(raw_usage, "output_tokens", None)
            or 0
        )
        total_tokens = int(getattr(raw_usage, "total_tokens", None) or (prompt_tokens + completion_tokens))

        cached_tokens = 0
        prompt_details = getattr(raw_usage, "prompt_tokens_details", None) or getattr(
            raw_usage, "input_tokens_details", None
        )
        if prompt_details is not None:
            cached_tokens = int(getattr(prompt_details, "cached_tokens", None) or 0)

        reasoning_tokens = 0
        comp_details = getattr(raw_usage, "completion_tokens_details", None) or getattr(
            raw_usage, "output_tokens_details", None
        )
        if comp_details is not None:
            reasoning_tokens = int(getattr(comp_details, "reasoning_tokens", None) or 0)

        visible_output_tokens = max(0, completion_tokens - reasoning_tokens)
        in_cost, cache_cost, out_cost, total_cost = self.pricing.compute_cost(
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            completion_tokens=completion_tokens,
        )
        gen_time = max(0.001, total_sec - ttft_sec)
        tok_per_sec = visible_output_tokens / gen_time if visible_output_tokens else 0.0

        return UsageMetrics(
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            completion_tokens=completion_tokens,
            reasoning_tokens=reasoning_tokens,
            visible_output_tokens=visible_output_tokens,
            total_tokens=total_tokens,
            ttft_sec=round(ttft_sec, 3),
            total_sec=round(total_sec, 3),
            output_tok_per_sec=round(tok_per_sec, 2),
            payload_bytes=payload_bytes,
            used_files_api=used_files_api,
            input_cost_usd=in_cost,
            cached_cost_usd=cache_cost,
            output_cost_usd=out_cost,
            total_cost_usd=total_cost,
        )

    def _call_chat_completions(
        self,
        case: EvalCase,
        messages: list[dict[str, Any]],
        payload_bytes: int,
        used_files_api: bool,
    ) -> ProviderResponse:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "reasoning_effort": case.reasoning_effort.value,
            "max_tokens": case.max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        # Never pass temperature (SubQ only accepts 1 or omitted)
        if case.tools:
            kwargs["tools"] = case.tools
            kwargs["tool_choice"] = case.tool_choice or "auto"
        elif case.response_format:
            kwargs["response_format"] = case.response_format

        extra_body: dict[str, Any] = {}
        extra_headers: dict[str, str] = {}
        if case.prompt_cache_key:
            extra_body["prompt_cache_key"] = case.prompt_cache_key
            extra_headers["x-session-id"] = case.prompt_cache_key
        if extra_body:
            kwargs["extra_body"] = extra_body
        if extra_headers:
            kwargs["extra_headers"] = extra_headers

        t0 = time.perf_counter()
        ttft: float | None = None
        chunks: list[str] = []
        tool_call_accum: dict[int, dict[str, Any]] = {}
        finish_reason: str | None = None
        raw_usage: Any = None

        stream = self.client.chat.completions.create(**kwargs)
        for event in stream:
            if getattr(event, "usage", None) is not None:
                raw_usage = event.usage
            if not getattr(event, "choices", None):
                continue
            choice = event.choices[0]
            if choice.finish_reason:
                finish_reason = choice.finish_reason
            delta = choice.delta
            if delta is None:
                continue
            if getattr(delta, "content", None):
                if ttft is None:
                    ttft = time.perf_counter() - t0
                chunks.append(delta.content)
            if getattr(delta, "tool_calls", None):
                if ttft is None:
                    ttft = time.perf_counter() - t0
                for tc in delta.tool_calls:
                    idx = tc.index if tc.index is not None else 0
                    slot = tool_call_accum.setdefault(
                        idx,
                        {
                            "id": "",
                            "type": "function",
                            "function": {"name": "", "arguments": ""},
                        },
                    )
                    if tc.id:
                        slot["id"] = tc.id
                    if tc.function:
                        if tc.function.name:
                            slot["function"]["name"] += tc.function.name
                        if tc.function.arguments:
                            slot["function"]["arguments"] += tc.function.arguments

        total_sec = time.perf_counter() - t0
        ttft_sec = ttft if ttft is not None else total_sec
        tool_calls = [tool_call_accum[i] for i in sorted(tool_call_accum)]
        usage = self._extract_usage(
            raw_usage=raw_usage,
            ttft_sec=ttft_sec,
            total_sec=total_sec,
            payload_bytes=payload_bytes,
            used_files_api=used_files_api,
        )
        return ProviderResponse(
            text="".join(chunks),
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            usage=usage,
        )

    def _call_responses_with_files_api(self, case: EvalCase) -> ProviderResponse:
        """Use SubQ Files API + Responses API when inline payload exceeds 22 MiB (or api_mode=responses)."""
        input_content: list[dict[str, Any]] = []
        used_files_api = False

        # Upload large text prompt as a .txt file if it would blow the 25 MiB inline cap
        user_bytes = case.user_prompt.encode("utf-8")
        if len(user_bytes) > self.inline_payload_limit_bytes:
            # Split off the final question section if present so the instruction stays inline
            marker = "\n\n---\nQUESTION:"
            if marker in case.user_prompt:
                corpus_part, question_part = case.user_prompt.rsplit(marker, 1)
                file_id = self._upload_bytes_cached(
                    corpus_part.encode("utf-8"),
                    f"{case.case_id}_context.txt",
                    "text/plain",
                )
                used_files_api = True
                input_content.append({"type": "input_file", "file_id": file_id})
                input_content.append(
                    {"type": "input_text", "text": f"---\nQUESTION:{question_part}"}
                )
            else:
                file_id = self._upload_bytes_cached(
                    user_bytes, f"{case.case_id}_context.txt", "text/plain"
                )
                used_files_api = True
                input_content.append({"type": "input_file", "file_id": file_id})
                input_content.append(
                    {
                        "type": "input_text",
                        "text": "Follow the instructions and answer the question in the attached file.",
                    }
                )
        else:
            input_content.append({"type": "input_text", "text": case.user_prompt})

        for att in case.attachments:
            if att.kind == "image":
                file_id = self._upload_file_cached(att.path, att.mime_type)
                used_files_api = True
                input_content.append({"type": "input_image", "file_id": file_id})
            else:
                file_id = self._upload_file_cached(att.path, att.mime_type)
                used_files_api = True
                input_content.append({"type": "input_file", "file_id": file_id})

        kwargs: dict[str, Any] = {
            "model": self.model,
            "instructions": case.system_prompt,
            "input": [{"role": "user", "content": input_content}],
            "reasoning": {"effort": case.reasoning_effort.value},
            "max_output_tokens": case.max_tokens,
            "stream": True,
        }
        if case.tools:
            # Convert Chat Completions tool definitions to Responses API flat function format
            kwargs["tools"] = [
                {
                    "type": "function",
                    "name": t["function"]["name"],
                    "description": t["function"].get("description", ""),
                    "parameters": t["function"].get("parameters", {}),
                }
                for t in case.tools
                if t.get("type") == "function"
            ]
        extra_headers: dict[str, str] = {}
        extra_body: dict[str, Any] = {}
        if case.prompt_cache_key:
            extra_headers["x-session-id"] = case.prompt_cache_key
            extra_body["prompt_cache_key"] = case.prompt_cache_key
        if extra_headers:
            kwargs["extra_headers"] = extra_headers
        if extra_body:
            kwargs["extra_body"] = extra_body

        payload_bytes = len(json.dumps(input_content).encode("utf-8"))
        t0 = time.perf_counter()
        ttft: float | None = None
        chunks: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        raw_usage: Any = None
        finish_reason: str | None = None

        stream = self.client.responses.create(**kwargs)
        for event in stream:
            etype = getattr(event, "type", "")
            if etype == "response.output_text.delta":
                if ttft is None:
                    ttft = time.perf_counter() - t0
                delta = getattr(event, "delta", "")
                if delta:
                    chunks.append(delta)
            elif etype == "response.completed":
                resp = getattr(event, "response", None)
                if resp is not None:
                    raw_usage = getattr(resp, "usage", None)
                    finish_reason = getattr(resp, "status", "completed")
                    for item in getattr(resp, "output", []) or []:
                        if getattr(item, "type", "") == "function_call":
                            tool_calls.append(
                                {
                                    "id": getattr(item, "call_id", ""),
                                    "type": "function",
                                    "function": {
                                        "name": getattr(item, "name", ""),
                                        "arguments": getattr(item, "arguments", "{}"),
                                    },
                                }
                            )

        total_sec = time.perf_counter() - t0
        ttft_sec = ttft if ttft is not None else total_sec
        usage = self._extract_usage(
            raw_usage=raw_usage,
            ttft_sec=ttft_sec,
            total_sec=total_sec,
            payload_bytes=payload_bytes,
            used_files_api=used_files_api,
        )
        return ProviderResponse(
            text="".join(chunks),
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            usage=usage,
        )

    def complete(self, case: EvalCase) -> ProviderResponse:
        if case.reasoning_effort not in (
            ReasoningEffort.LOW,
            ReasoningEffort.HIGH,
            ReasoningEffort.MAX,
        ):
            raise ValueError(f"Unsupported reasoning_effort: {case.reasoning_effort}")

        est_tokens = fast_estimate_tokens(case.system_prompt) + fast_estimate_tokens(
            case.user_prompt
        )
        if est_tokens + case.max_tokens > MAX_SAVANT_CONTEXT_TOKENS:
            raise ValueError(
                f"Estimated tokens ({est_tokens} + {case.max_tokens}) exceed "
                f"Savant 1.4 limit ({MAX_SAVANT_CONTEXT_TOKENS})."
            )

        self._limiter.wait_if_needed(est_tokens)

        use_responses = self.api_mode == "responses"
        messages: list[dict[str, Any]] = []
        used_files_api = False
        payload_bytes = 0

        if not use_responses:
            messages, used_files_api = self._build_chat_messages(case)
            payload_bytes = estimate_payload_bytes(messages)
            if payload_bytes > self.inline_payload_limit_bytes:
                # SubQ inline payload cap is 25 MiB; auto-switch to Files API + Responses API
                use_responses = True

        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                if use_responses:
                    resp = self._call_responses_with_files_api(case)
                else:
                    resp = self._call_chat_completions(
                        case, messages, payload_bytes, used_files_api
                    )
                self._limiter.record(resp.usage.prompt_tokens or est_tokens)
                return resp
            except (RateLimitError, APITimeoutError) as exc:
                last_err = exc
                if attempt >= self.max_retries:
                    break
                backoff = min(60.0, (2.0**attempt) * 3.0)
                time.sleep(backoff)
            except APIStatusError as exc:
                last_err = exc
                if exc.status_code in (500, 502, 503, 504) and attempt < self.max_retries:
                    backoff = min(60.0, (2.0**attempt) * 3.0)
                    time.sleep(backoff)
                    continue
                raise

        assert last_err is not None
        raise last_err

    def ping(self) -> dict[str, Any]:
        """Verify auth, streaming, reasoning_tokens reporting, and prompt_cache_key support."""
        from savant_eval.config import ScorecardBucket, Tier

        probe = EvalCase(
            case_id="ping_probe",
            suite="ping",
            tier=Tier.TIER3_SYSTEMS,
            bucket=ScorecardBucket.EFFICIENCY_ECONOMICS,
            title="SubQ Savant 1.4 API Ping",
            target_context_tokens=128,
            reasoning_effort=ReasoningEffort.LOW,
            max_tokens=512,
            system_prompt="Reply concisely with exact text.",
            user_prompt="Respond with exactly: SAVANT_PING_OK",
            prompt_cache_key="savant-eval-ping-check",
            grader_type="exact_substrings",
            expected={"substrings": ["SAVANT_PING_OK"]},
        )
        resp = self.complete(probe)
        return {
            "ok": "SAVANT_PING_OK" in resp.text,
            "model": self.model,
            "base_url": self.base_url,
            "response": resp.text.strip(),
            "usage": resp.usage.model_dump(),
        }
