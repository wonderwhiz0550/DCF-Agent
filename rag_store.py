"""
Phase 2: Supabase (pgvector) + Gemini Embeddings RAG Store.

Lightweight, zero-PyTorch design built for 8 GB RAM laptops and
Streamlit Community Cloud's 1 GB RAM limit. Includes fail-safe telemetry
logging to `public.llm_usage_logs` for the hidden `?view=admin` dashboard.
"""
from __future__ import annotations

import hashlib
import io
import math
import os
import re
import time
from typing import Any

from google import genai
from google.genai import types
from supabase import Client, create_client

from telemetry import estimate_tokens, is_quota_error, log_llm_call

EMBED_MODEL = "gemini-embedding-001"
EMBED_DIM = 768
CHUNK_SIZE = 2800     # ~700 tokens
CHUNK_OVERLAP = 300   # ~75 tokens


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


def embed_texts(
    texts: list[str],
    api_key: str | None = None,
    task_type: str = "RETRIEVAL_DOCUMENT",
    *,
    ticker: str = "",
    market: str = "US",
    run_id: str | None = None,
    stage: str | None = None,
    supabase_url: str | None = None,
    supabase_key: str | None = None,
) -> list[list[float]]:
    """Embeds a list of strings in batches using Gemini's free embedding API.

    Note: google-genai's EmbedContentResponse does not currently expose
    usageMetadata in Python, so embedding token counts are estimated (~4 chars/token)
    and tagged with `tokens_estimated=True`.
    """
    if not texts:
        return []
    client = _get_genai_client(api_key)
    vectors: list[list[float]] = []
    batch_size = 50
    log_stage = stage or ("embedding_query" if task_type == "RETRIEVAL_QUERY" else "embedding_ingest")

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        est_in = estimate_tokens(batch)
        t0 = time.perf_counter()
        try:
            resp = client.models.embed_content(
                model=EMBED_MODEL,
                contents=batch,
                config=types.EmbedContentConfig(
                    task_type=task_type,
                    output_dimensionality=EMBED_DIM,
                ),
            )
            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            for emb in resp.embeddings:
                vectors.append(_l2_normalize(list(emb.values)))
            log_llm_call(
                stage=log_stage,
                provider="gemini",
                model=EMBED_MODEL,
                ticker=ticker,
                market=market,
                run_id=run_id,
                input_tokens=est_in,
                output_tokens=0,
                total_tokens=est_in,
                tokens_estimated=True,
                latency_ms=elapsed_ms,
                status="success",
                metadata={"batch_size": len(batch), "task_type": task_type},
                supabase_url=supabase_url,
                supabase_key=supabase_key,
            )
        except Exception as e:
            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            log_llm_call(
                stage=log_stage,
                provider="gemini",
                model=EMBED_MODEL,
                ticker=ticker,
                market=market,
                run_id=run_id,
                input_tokens=est_in,
                output_tokens=0,
                total_tokens=0,
                tokens_estimated=True,
                latency_ms=elapsed_ms,
                status="quota_429" if is_quota_error(e) else "error",
                error_msg=f"{type(e).__name__}: {e}",
                metadata={"batch_size": len(batch), "task_type": task_type},
                supabase_url=supabase_url,
                supabase_key=supabase_key,
            )
            raise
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
    supabase_url: str | None = None,
    supabase_key: str | None = None,
    run_id: str | None = None,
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

    # Cap per filing to keep free-tier storage & latency fast
    max_chunks = 120
    all_rows = all_rows[:max_chunks]
    all_texts = all_texts[:max_chunks]

    embeddings = embed_texts(
        all_texts,
        api_key=google_api_key,
        task_type="RETRIEVAL_DOCUMENT",
        ticker=ticker,
        market=market,
        run_id=run_id,
        stage="embedding_ingest",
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
) -> dict[str, Any]:
    """Fetches latest 10-K (and 10-Q) from SEC EDGAR via edgartools and indexes into Supabase."""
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
                market="US",
                filing_type=form_type,
                filing_date=filing_date,
                sections=sections,
                accession_no=str(getattr(filing, "accession_no", "")),
                source_url=str(getattr(filing, "homepage_url", "")),
                google_api_key=google_api_key,
                supabase_url=supabase_url,
                supabase_key=supabase_key,
                run_id=run_id,
            )
            total_added += added
            ingested_labels.append(f"{form_type} ({filing_date}, +{added} chunks)")
        except Exception as e:
            ingested_labels.append(f"{form_type} failed: {type(e).__name__}: {str(e)[:120]}")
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
        supabase_url=supabase_url,
        supabase_key=supabase_key,
        run_id=run_id,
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
    run_id: str | None = None,
    market: str = "US",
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
        stage="embedding_query",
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
