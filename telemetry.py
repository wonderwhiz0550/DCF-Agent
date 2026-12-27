"""
Fail-safe telemetry logger for LLM, embedding, and cache-hit events.

Writes structured usage rows to Supabase `public.llm_usage_logs` for the
hidden `?view=admin` observability dashboard. Every write is wrapped in
try/except so logging hiccups can never break a stock valuation.
"""
from __future__ import annotations

import os
from typing import Any

from supabase import Client, create_client

_QUOTA_MARKERS = (
    "429",
    "resource_exhausted",
    "quota",
    "rate limit",
    "rate_limit",
    "too many requests",
)


def is_quota_error(exc: Exception | str) -> bool:
    """Returns True when an exception looks like an HTTP 429 / quota limit error."""
    if isinstance(exc, str):
        text = exc.lower()
    else:
        text = f"{type(exc).__name__} {exc}".lower()
    return any(m in text for m in _QUOTA_MARKERS)


def estimate_tokens(texts: list[str]) -> int:
    """Rough ~4 chars/token estimate used when an API SDK omits usage metadata."""
    return sum(max(1, len(t or "") // 4) for t in texts)


def extract_gemini_usage(resp: Any) -> tuple[int, int, int, int]:
    """Extracts (input_tokens, output_tokens, reasoning_tokens, total_tokens)
    from a google-genai GenerateContentResponse."""
    meta = getattr(resp, "usage_metadata", None)
    if meta is None:
        return 0, 0, 0, 0
    in_tok = int(getattr(meta, "prompt_token_count", 0) or 0)
    out_tok = int(getattr(meta, "candidates_token_count", 0) or 0)
    reason_tok = int(getattr(meta, "thoughts_token_count", 0) or 0)
    total_tok = int(getattr(meta, "total_token_count", 0) or (in_tok + out_tok + reason_tok))
    return in_tok, out_tok, reason_tok, total_tok


def extract_groq_usage(resp: Any) -> tuple[int, int, int, int]:
    """Extracts (input_tokens, output_tokens, reasoning_tokens, total_tokens)
    from a Groq ChatCompletion response."""
    usage = getattr(resp, "usage", None)
    if usage is None:
        return 0, 0, 0, 0
    in_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
    out_tok = int(getattr(usage, "completion_tokens", 0) or 0)
    details = getattr(usage, "completion_tokens_details", None)
    reason_tok = int(getattr(details, "reasoning_tokens", 0) or 0) if details is not None else 0
    total_tok = int(getattr(usage, "total_tokens", 0) or (in_tok + out_tok))
    return in_tok, out_tok, reason_tok, total_tok


def _get_client(supabase_url: str | None = None, supabase_key: str | None = None) -> Client | None:
    url = supabase_url or os.environ.get("SUPABASE_URL")
    key = supabase_key or os.environ.get("SUPABASE_KEY")
    if not url or not key:
        return None
    return create_client(url, key)


def log_llm_call(
    *,
    stage: str,
    provider: str,
    model: str = "",
    ticker: str = "",
    market: str = "US",
    run_id: str | None = None,
    is_fallback: bool = False,
    iteration: int = 0,
    input_tokens: int = 0,
    output_tokens: int = 0,
    reasoning_tokens: int = 0,
    total_tokens: int | None = None,
    tokens_estimated: bool = False,
    latency_ms: int = 0,
    status: str = "success",
    error_msg: str = "",
    metadata: dict[str, Any] | None = None,
    supabase_url: str | None = None,
    supabase_key: str | None = None,
) -> bool:
    """Inserts one row into `public.llm_usage_logs`. Never raises."""
    try:
        sb = _get_client(supabase_url, supabase_key)
        if sb is None:
            return False

        total = (
            int(total_tokens)
            if total_tokens is not None
            else int(input_tokens) + int(output_tokens) + int(reasoning_tokens)
        )
        row: dict[str, Any] = {
            "run_id": run_id or None,
            "ticker": (ticker or "").upper(),
            "market": (market or "US").upper(),
            "stage": stage,
            "provider": provider,
            "model": model,
            "is_fallback": bool(is_fallback),
            "iteration": int(iteration or 0),
            "input_tokens": int(input_tokens or 0),
            "output_tokens": int(output_tokens or 0),
            "reasoning_tokens": int(reasoning_tokens or 0),
            "total_tokens": total,
            "tokens_estimated": bool(tokens_estimated),
            "latency_ms": max(int(latency_ms or 0), 0),
            "status": status,
            "error_msg": (error_msg or "")[:400],
            "metadata": metadata or {},
        }
        sb.table("llm_usage_logs").insert(row).execute()
        return True
    except Exception as exc:
        print(f"TELEMETRY_LOG_SKIPPED: {type(exc).__name__}: {str(exc)[:180]}")
        return False
