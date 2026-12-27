"""
Phase 2: Supabase (pgvector) + Gemini Embeddings RAG Store.

Lightweight, zero-PyTorch design built for 8 GB RAM laptops and
Streamlit Community Cloud's 1 GB RAM limit.

Fix for missing 10-Q filings on Gemini Free Tier (`gemini-embedding-001`,
30,000 TPM / 100 RPM / 1,000 RPD):
  - Token-budgeted batching (max 16 chunks and <= 10,000 est. tokens per request)
  - Thread-safe rolling 62s TPM pacing for document ingestion (<= 25,000 est. tokens/min)
  - Reactive retry on per-minute `429 RESOURCE_EXHAUSTED` honoring `retryDelay`
    (fails fast on daily/PerDay quota exhaustion so Streamlit never stalls)
  - Fast-path query embeddings (no proactive sleep for ~20-token retrieval queries)
  - Surfaces filing ingestion errors explicitly instead of swallowing them silently
"""
from __future__ import annotations

import hashlib
import io
import math
import os
import re
import threading
import time
from collections import deque
from typing import Any

from google import genai
from google.genai import types
from supabase import Client, create_client

try:
    import telemetry
except ImportError:
    telemetry = None  # allows standalone use without telemetry.py

EMBED_MODEL = "gemini-embedding-001"
EMBED_DIM = 768
CHUNK_SIZE = 2800     # ~700 tokens
CHUNK_OVERLAP = 300   # ~75 tokens
MAX_CHUNKS_PER_FILING = 120

# Free-tier rate-limit guards for `gemini-embedding-001` (30K TPM / 100 RPM / 1K RPD)
EMBED_BATCH_SIZE = 16
EMBED_MAX_BATCH_TOKENS = 10_000
EMBED_TPM_BUDGET = 25_000
EMBED_WINDOW_SECONDS = 62.0
EMBED_MAX_RETRIES = 3

# Module-level rolling token window shared across calls in the same Python process
_EMBED_RATE_LOCK = threading.Lock()
_EMBED_WINDOW: deque[tuple[float, int]] = deque()


def get_supabase_client(url: str | None = None, key: str | None = None) -> Client | None:
    sb_url = url or os.environ.get("SUPABASE_URL")
    sb_key = key or os.environ.get("SUPABASE_KEY")
    if not sb_url or not sb_key:
        return None
    return create_client(sb_url, sb_key)


def _get_genai_client(api_key: str | None = None) -> genai.Client:
    key = api_key or os.environ.get("GOOGLE_API_KEY")
    if not key:
        raise RuntimeError("GOOGLE_API_KEY is required for Gemini embeddings.")
    return genai.Client(api_key=key)


def _l2_normalize(vec: list[float]) -> list[float]:
    """L2-normalizes truncated embeddings (required for gemini-embedding-001 when dim < 3072)."""
    norm = math.sqrt(sum(x * x for x in vec))
    if norm <= 0:
        return vec
    return [x / norm for x in vec]


def _estimate_tokens(texts: list[str]) -> int:
    """Uses telemetry.estimate_tokens when available (~4 chars/token)."""
    if telemetry is not None and hasattr(telemetry, "estimate_tokens"):
        return int(telemetry.estimate_tokens(texts))
    total_chars = sum(len(t or "") for t in texts)
    return max(1, math.ceil(total_chars / 4)) if total_chars > 0 else 0


def _is_quota_error(exc: Exception) -> bool:
    if telemetry is not None and hasattr(telemetry, "is_quota_error"):
        return bool(telemetry.is_quota_error(exc))
    msg = f"{type(exc).__name__} {exc}".lower()
    return any(m in msg for m in ("429", "resource_exhausted", "quota", "rate limit", "rate_limit", "too many requests"))


def _is_daily_quota_error(exc: Exception) -> bool:
    """Returns True if a 429 indicates daily quota exhaustion (retrying won't help until midnight PT)."""
    msg = str(exc).lower()
    if re.search(r"limit['\"]?\s*[:=]\s*0\b", msg):
        return True
    return any(marker in msg for marker in ("perday", "per_day", "per day", "rpd", "daily"))


def _parse_retry_delay_seconds(exc: Exception, default: float = EMBED_WINDOW_SECONDS) -> float:
    """Extracts server-suggested wait duration from Gemini 429 error bodies."""
    msg = str(exc)
    patterns = (
        r"retryDelay['\"]?\s*[:=]\s*['\"]?(\d+(?:\.\d+)?)s",
        r"retry in\s+(\d+(?:\.\d+)?)\s*s",
    )
    for pat in patterns:
        match = re.search(pat, msg, flags=re.IGNORECASE)
        if match:
            try:
                delay = float(match.group(1)) + 1.5  # small safety buffer
                return min(max(delay, 2.0), 75.0)
            except ValueError:
                pass
    return default


def _build_token_budget_batches(
    texts: list[str],
    max_items: int = EMBED_BATCH_SIZE,
    max_tokens: int = EMBED_MAX_BATCH_TOKENS,
) -> list[list[str]]:
    """Groups texts into batches capped by both item count and estimated token budget."""
    batches: list[list[str]] = []
    current: list[str] = []
    current_tokens = 0

    for text in texts:
        tok = max(1, _estimate_tokens([text]))
        if current and (len(current) >= max_items or current_tokens + tok > max_tokens):
            batches.append(current)
            current = []
            current_tokens = 0
        current.append(text)
        current_tokens += tok

    if current:
        batches.append(current)
    return batches


def _acquire_embed_slot(est_tokens: int) -> tuple[float, int]:
    """Blocks until adding `est_tokens` stays within the rolling 62s TPM budget."""
    while True:
        wait_for = 0.0
        with _EMBED_RATE_LOCK:
            now = time.monotonic()
            cutoff = now - EMBED_WINDOW_SECONDS
            while _EMBED_WINDOW and _EMBED_WINDOW[0][0] <= cutoff:
                _EMBED_WINDOW.popleft()

            used = sum(tok for _, tok in _EMBED_WINDOW)
            if not _EMBED_WINDOW or used + est_tokens <= EMBED_TPM_BUDGET:
                slot = (now, est_tokens)
                _EMBED_WINDOW.append(slot)
                return slot

            oldest_ts = _EMBED_WINDOW[0][0]
            wait_for = max((oldest_ts + EMBED_WINDOW_SECONDS) - now + 0.25, 0.25)

        time.sleep(wait_for)


def _release_embed_slot(slot: tuple[float, int] | None) -> None:
    """Removes a reservation if a request was rejected (e.g., 429 or network error)."""
    if slot is None:
        return
    with _EMBED_RATE_LOCK:
        try:
            _EMBED_WINDOW.remove(slot)
        except ValueError:
            pass


def _log_embed_call(
    *,
    stage: str,
    ticker: str,
    market: str,
    run_id: str | None,
    iteration: int,
    input_tokens: int,
    total_tokens: int,
    latency_ms: int,
    status: str,
    error_msg: str,
    metadata: dict[str, Any],
    supabase_url: str | None,
    supabase_key: str | None,
) -> None:
    if telemetry is None:
        return
    telemetry.log_llm_call(
        stage=stage,
        provider="gemini",
        model=EMBED_MODEL,
        ticker=ticker,
        market=market,
        run_id=run_id,
        iteration=iteration,
        input_tokens=input_tokens,
        output_tokens=0,
        reasoning_tokens=0,
        total_tokens=total_tokens,
        tokens_estimated=True,
        latency_ms=latency_ms,
        status=status,
        error_msg=error_msg,
        metadata=metadata,
        supabase_url=supabase_url,
        supabase_key=supabase_key,
    )


def embed_texts(
    texts: list[str],
    api_key: str | None = None,
    task_type: str = "RETRIEVAL_DOCUMENT",
    ticker: str = "",
    market: str = "US",
    run_id: str | None = None,
    iteration: int = 0,
    supabase_url: str | None = None,
    supabase_key: str | None = None,
) -> list[list[float]]:
    """Embeds texts with Gemini Free Tier rate-limit pacing, retry on per-minute 429,
    L2 normalization (for 768-dim pgvector), and fail-safe telemetry logging.
    """
    if not texts:
        return []

    client = _get_genai_client(api_key)
    stage = "embedding_ingest" if task_type == "RETRIEVAL_DOCUMENT" else "embedding_query"
    is_ingest = task_type == "RETRIEVAL_DOCUMENT"
    batches = _build_token_budget_batches(texts) if is_ingest else [texts]
    vectors: list[list[float]] = []

    for batch_idx, batch in enumerate(batches):
        est_tokens = _estimate_tokens(batch)
        batch_vectors: list[list[float]] | None = None

        for attempt in range(1, EMBED_MAX_RETRIES + 1):
            slot = _acquire_embed_slot(est_tokens) if is_ingest else None
            t0 = time.monotonic()
            try:
                resp = client.models.embed_content(
                    model=EMBED_MODEL,
                    contents=batch,
                    config=types.EmbedContentConfig(
                        task_type=task_type,
                        output_dimensionality=EMBED_DIM,
                    ),
                )
                latency_ms = int((time.monotonic() - t0) * 1000)
                batch_vectors = [_l2_normalize(list(emb.values)) for emb in resp.embeddings]
                _log_embed_call(
                    stage=stage,
                    ticker=ticker,
                    market=market,
                    run_id=run_id,
                    iteration=iteration,
                    input_tokens=est_tokens,
                    total_tokens=est_tokens,
                    latency_ms=latency_ms,
                    status="success",
                    error_msg="",
                    metadata={
                        "batch_index": batch_idx,
                        "batch_size": len(batch),
                        "attempt": attempt,
                    },
                    supabase_url=supabase_url,
                    supabase_key=supabase_key,
                )
                break
            except Exception as e:
                latency_ms = int((time.monotonic() - t0) * 1000)
                _release_embed_slot(slot)
                quota = _is_quota_error(e)
                _log_embed_call(
                    stage=stage,
                    ticker=ticker,
                    market=market,
                    run_id=run_id,
                    iteration=iteration,
                    input_tokens=est_tokens,
                    total_tokens=0,
                    latency_ms=latency_ms,
                    status="quota_429" if quota else "error",
                    error_msg=f"{type(e).__name__}: {str(e)[:450]}",
                    metadata={
                        "batch_index": batch_idx,
                        "batch_size": len(batch),
                        "attempt": attempt,
                    },
                    supabase_url=supabase_url,
                    supabase_key=supabase_key,
                )
                if quota and not _is_daily_quota_error(e) and attempt < EMBED_MAX_RETRIES:
                    delay = _parse_retry_delay_seconds(e, default=EMBED_WINDOW_SECONDS)
                    print(
                        f"EMBED_RATE_LIMIT_RETRY: {ticker} {stage} batch {batch_idx + 1}/{len(batches)} "
                        f"hit 429; sleeping {delay:.1f}s (attempt {attempt}/{EMBED_MAX_RETRIES})",
                        flush=True,
                    )
                    time.sleep(delay)
                    continue
                raise

        if batch_vectors is None:
            raise RuntimeError(f"Embedding failed for {ticker} batch {batch_idx + 1}/{len(batches)}.")
        vectors.extend(batch_vectors)

    return vectors


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Splits long filing text into overlapping chunks on paragraph/sentence boundaries."""
    cleaned = re.sub(r"\n{3,}", "\n\n", (text or "").strip())
    if not cleaned:
        return []
    chunks: list[str] = []
    start = 0
    n = len(cleaned)
    while start < n:
        end = min(start + chunk_size, n)
        if end < n:
            split_at = cleaned.rfind("\n\n", start, end)
            if split_at == -1 or split_at <= start + chunk_size // 2:
                split_at = cleaned.rfind(". ", start, end)
            if split_at != -1 and split_at > start + chunk_size // 2:
                end = split_at + 1
        chunk = cleaned[start:end].strip()
        if len(chunk) > 80:
            chunks.append(chunk)
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return chunks


def _filing_exists(sb: Client, ticker: str, filing_type: str, filing_date: str) -> bool:
    res = (
        sb.table("filings_metadata")
        .select("id")
        .eq("ticker", ticker)
        .eq("filing_type", filing_type)
        .eq("filing_date", filing_date)
        .limit(1)
        .execute()
    )
    return bool(res.data)


def _store_sections(
    sb: Client,
    ticker: str,
    market: str,
    filing_type: str,
    filing_date: str,
    sections: dict[str, str],
    accession_no: str = "",
    source_url: str = "",
    google_api_key: str | None = None,
    run_id: str | None = None,
    supabase_url: str | None = None,
    supabase_key: str | None = None,
) -> int:
    """Chunks, embeds, and upserts filing sections into Supabase."""
    if _filing_exists(sb, ticker, filing_type, filing_date):
        return 0

    all_rows: list[dict[str, Any]] = []
    all_texts: list[str] = []
    idx = 0
    for section_name, section_text in sections.items():
        for ch in chunk_text(section_text):
            all_texts.append(f"[{ticker} {filing_type} {filing_date} | {section_name}]\n{ch}")
            all_rows.append(
                {
                    "ticker": ticker,
                    "market": market,
                    "filing_type": filing_type,
                    "section": section_name,
                    "filing_date": filing_date,
                    "chunk_index": idx,
                    "content": ch,
                }
            )
            idx += 1

    if not all_rows:
        return 0

    all_rows = all_rows[:MAX_CHUNKS_PER_FILING]
    all_texts = all_texts[:MAX_CHUNKS_PER_FILING]

    embeddings = embed_texts(
        all_texts,
        api_key=google_api_key,
        task_type="RETRIEVAL_DOCUMENT",
        ticker=ticker,
        market=market,
        run_id=run_id,
        supabase_url=supabase_url,
        supabase_key=supabase_key,
    )

    meta_res = (
        sb.table("filings_metadata")
        .insert(
            {
                "ticker": ticker,
                "market": market,
                "filing_type": filing_type,
                "filing_date": filing_date,
                "accession_no": accession_no,
                "source_url": source_url,
                "chunk_count": len(all_rows),
            }
        )
        .execute()
    )
    filing_id = meta_res.data[0]["id"]

    for row, emb in zip(all_rows, embeddings):
        row["filing_id"] = filing_id
        row["embedding"] = emb

    for i in range(0, len(all_rows), 40):
        sb.table("filing_chunks").insert(all_rows[i : i + 40]).execute()

    return len(all_rows)


def ingest_us_sec_filings(
    ticker: str,
    supabase_url: str | None = None,
    supabase_key: str | None = None,
    google_api_key: str | None = None,
    edgar_user_agent: str | None = None,
    run_id: str | None = None,
    market: str = "US",
    iteration: int = 0,
) -> dict[str, Any]:
    """Fetches latest 10-K and 10-Q from SEC EDGAR via edgartools and indexes into Supabase."""
    sb = get_supabase_client(supabase_url, supabase_key)
    if sb is None:
        return {"status": "skipped", "reason": "Supabase not configured", "chunks_added": 0}

    ua = edgar_user_agent or os.environ.get("SEC_EDGAR_USER_AGENT") or "ExpectationInvestingApp research@example.com"
    try:
        from edgar import Company, set_identity

        set_identity(ua)
        company = Company(ticker.replace("-", "."))
    except Exception as e:
        return {"status": "error", "reason": f"EDGAR lookup failed: {e}", "chunks_added": 0}

    total_added = 0
    ingested_labels: list[str] = []

    for form_type in ("10-K", "10-Q"):
        try:
            filing = company.get_filings(form=form_type).latest(1)
            if filing is None:
                continue
            filing_date = str(getattr(filing, "filing_date", "unknown"))
            if _filing_exists(sb, ticker, form_type, filing_date):
                ingested_labels.append(f"{form_type} ({filing_date}, cached)")
                continue

            obj = filing.obj()
            sections: dict[str, str] = {}
            if form_type == "10-K" and obj is not None:
                for label, attr in (
                    ("Item 1: Business", "item1"),
                    ("Item 1A: Risk Factors", "item1a"),
                    ("Item 7: MD&A", "item7"),
                ):
                    txt = getattr(obj, attr, None)
                    if txt:
                        sections[label] = str(txt)
            if not sections:
                raw_txt = filing.text()
                if raw_txt:
                    sections[f"{form_type} Full Text (Excerpt)"] = raw_txt[:120_000]

            added = _store_sections(
                sb=sb,
                ticker=ticker,
                market=market,
                filing_type=form_type,
                filing_date=filing_date,
                sections=sections,
                accession_no=str(getattr(filing, "accession_no", "")),
                source_url=str(getattr(filing, "homepage_url", "")),
                google_api_key=google_api_key,
                run_id=run_id,
                supabase_url=supabase_url,
                supabase_key=supabase_key,
            )
            total_added += added
            ingested_labels.append(f"{form_type} ({filing_date}, +{added} chunks)")
        except Exception as e:
            err_label = f"{form_type} failed: {type(e).__name__}: {str(e)[:160]}"
            ingested_labels.append(err_label)
            print(f"INGEST_ERROR ({ticker}): {err_label}", flush=True)
            continue

    return {"status": "ok", "filings": ingested_labels, "chunks_added": total_added}


def ingest_pdf_report(
    ticker: str,
    market: str,
    filing_type: str,
    filing_date: str,
    pdf_bytes: bytes,
    supabase_url: str | None = None,
    supabase_key: str | None = None,
    google_api_key: str | None = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Indexes an uploaded PDF (e.g., Indian Annual Report / BSE-NSE filing) into Supabase."""
    sb = get_supabase_client(supabase_url, supabase_key)
    if sb is None:
        return {"status": "skipped", "reason": "Supabase not configured", "chunks_added": 0}

    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(pdf_bytes))
    pages_text = []
    for i, page in enumerate(reader.pages[:150]):
        txt = page.extract_text() or ""
        if txt.strip():
            pages_text.append(f"[Page {i + 1}]\n{txt}")

    full_text = "\n\n".join(pages_text)
    file_hash = hashlib.sha256(pdf_bytes).hexdigest()[:16]
    added = _store_sections(
        sb=sb,
        ticker=ticker,
        market=market,
        filing_type=filing_type,
        filing_date=filing_date,
        sections={f"{filing_type} PDF": full_text},
        accession_no=file_hash,
        google_api_key=google_api_key,
        run_id=run_id,
        supabase_url=supabase_url,
        supabase_key=supabase_key,
    )
    return {"status": "ok", "chunks_added": added}


def retrieve_chunks(
    ticker: str,
    query: str,
    top_k: int = 5,
    match_threshold: float = 0.35,
    supabase_url: str | None = None,
    supabase_key: str | None = None,
    google_api_key: str | None = None,
    market: str = "US",
    run_id: str | None = None,
    iteration: int = 0,
) -> list[dict[str, Any]]:
    """Retrieves top-k semantically similar filing chunks from Supabase pgvector."""
    sb = get_supabase_client(supabase_url, supabase_key)
    if sb is None:
        return []

    q_vec = embed_texts(
        [query],
        api_key=google_api_key,
        task_type="RETRIEVAL_QUERY",
        ticker=ticker,
        market=market,
        run_id=run_id,
        iteration=iteration,
        supabase_url=supabase_url,
        supabase_key=supabase_key,
    )[0]
    res = sb.rpc(
        "match_filing_chunks",
        {
            "query_embedding": q_vec,
            "filter_ticker": ticker,
            "match_count": top_k,
            "match_threshold": match_threshold,
        },
    ).execute()
    return res.data or []
