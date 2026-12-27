"""
Phases 3 & 4: Three-Stage Agentic Research Workflow (Planner -> Researcher -> Critic)
with Supabase RAG + Live Web/News Search (`ddgs`) + Deterministic DCF Sensitivity Tool
+ Fail-Safe LLM/Embedding Telemetry.

Drop-in replacement for `fetch_genai_stock_analysis()` in ExpectationInvesting_Code.py.
Uses LangGraph + Gemini 3.5 Flash Lite (primary) with Groq GPT-OSS 120B fallback.
"""
from __future__ import annotations

import json
import os
import time
import uuid
from datetime import datetime
from typing import Any, TypedDict
from zoneinfo import ZoneInfo

from langgraph.graph import END, StateGraph

from ExpectationInvesting_Code import MARKET_PRESETS, fetch_genai_stock_analysis
from rag_store import ingest_us_sec_filings, retrieve_chunks
from telemetry import (
    extract_gemini_usage,
    extract_groq_usage,
    is_quota_error,
    log_llm_call,
)
from tools import format_sensitivity_block, run_dcf_sensitivity, search_news, search_web

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"


class ResearchState(TypedDict):
    run_id: str
    ticker: str
    company_name: str
    market: str
    dcf_context: str
    today: str
    rag_queries: list[str]
    web_queries: list[str]
    retrieved_chunks: list[dict[str, Any]]
    web_results: list[dict[str, str]]
    sensitivity_report: dict[str, Any]
    draft_brief: str
    critique_rag_gaps: list[str]
    critique_web_gaps: list[str]
    iteration: int
    provider_used: str
    api_keys: dict[str, str | None]
    market_data: dict[str, Any] | None
    run_cfg: dict[str, Any] | None


def _call_llm(
    prompt: str,
    api_keys: dict[str, str | None],
    *,
    stage: str,
    ticker: str = "",
    market: str = "US",
    run_id: str | None = None,
    iteration: int = 0,
    temperature: float = 0.2,
    metadata: dict[str, Any] | None = None,
) -> tuple[str, str]:
    """Calls Gemini 3.5 Flash Lite first, falling back to Groq openai/gpt-oss-120b
    on quota/error. Logs every attempt (including failed primary calls) to Supabase."""
    google_key = api_keys.get("GOOGLE_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    groq_key = api_keys.get("GROQ_API_KEY") or os.environ.get("GROQ_API_KEY")
    sb_url = api_keys.get("SUPABASE_URL") or os.environ.get("SUPABASE_URL")
    sb_key = api_keys.get("SUPABASE_KEY") or os.environ.get("SUPABASE_KEY")

    gemini_model = api_keys.get("GEMINI_MODEL") or os.environ.get("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL
    groq_model = api_keys.get("GROQ_MODEL") or os.environ.get("GROQ_MODEL") or DEFAULT_GROQ_MODEL

    errors = []
    attempted_primary = False

    if google_key:
        attempted_primary = True
        t0 = time.perf_counter()
        try:
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=google_key)
            resp = client.models.generate_content(
                model=gemini_model,
                contents=prompt,
                config=types.GenerateContentConfig(temperature=temperature),
            )
            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            text = (resp.text or "").strip()
            in_tok, out_tok, reason_tok, total_tok = extract_gemini_usage(resp)
            if not text:
                raise RuntimeError("Gemini returned an empty response")
            log_llm_call(
                stage=stage,
                provider="gemini",
                model=gemini_model,
                ticker=ticker,
                market=market,
                run_id=run_id,
                is_fallback=False,
                iteration=iteration,
                input_tokens=in_tok,
                output_tokens=out_tok,
                reasoning_tokens=reason_tok,
                total_tokens=total_tok,
                latency_ms=elapsed_ms,
                status="success",
                metadata=metadata,
                supabase_url=sb_url,
                supabase_key=sb_key,
            )
            return text, f"Gemini ({gemini_model}, Agentic RAG + Tools)"
        except Exception as e:
            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            log_llm_call(
                stage=stage,
                provider="gemini",
                model=gemini_model,
                ticker=ticker,
                market=market,
                run_id=run_id,
                is_fallback=False,
                iteration=iteration,
                latency_ms=elapsed_ms,
                status="quota_429" if is_quota_error(e) else "error",
                error_msg=f"{type(e).__name__}: {e}",
                metadata=metadata,
                supabase_url=sb_url,
                supabase_key=sb_key,
            )
            errors.append(f"Gemini: {e}")

    if groq_key:
        t0 = time.perf_counter()
        try:
            from groq import Groq

            client = Groq(api_key=groq_key)
            resp = client.chat.completions.create(
                model=groq_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                reasoning_effort="low",
            )
            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            text = (resp.choices[0].message.content or "").strip()
            in_tok, out_tok, reason_tok, total_tok = extract_groq_usage(resp)
            if not text:
                raise RuntimeError("Groq returned an empty response")
            log_llm_call(
                stage=stage,
                provider="groq",
                model=groq_model,
                ticker=ticker,
                market=market,
                run_id=run_id,
                is_fallback=attempted_primary,
                iteration=iteration,
                input_tokens=in_tok,
                output_tokens=out_tok,
                reasoning_tokens=reason_tok,
                total_tokens=total_tok,
                latency_ms=elapsed_ms,
                status="success",
                metadata=metadata,
                supabase_url=sb_url,
                supabase_key=sb_key,
            )
            return text, f"Groq ({groq_model}, Agentic RAG + Tools)"
        except Exception as e:
            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            log_llm_call(
                stage=stage,
                provider="groq",
                model=groq_model,
                ticker=ticker,
                market=market,
                run_id=run_id,
                is_fallback=attempted_primary,
                iteration=iteration,
                latency_ms=elapsed_ms,
                status="quota_429" if is_quota_error(e) else "error",
                error_msg=f"{type(e).__name__}: {e}",
                metadata=metadata,
                supabase_url=sb_url,
                supabase_key=sb_key,
            )
            errors.append(f"Groq: {e}")

    raise RuntimeError(" | ".join(errors) or "No LLM API key configured (GOOGLE_API_KEY / GROQ_API_KEY).")


def _parse_json_block(raw: str) -> Any:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
    return json.loads(cleaned.strip())


# --------------------------------------------------------------------------- #
# Stage 1: Planner Node
# --------------------------------------------------------------------------- #
def planner_node(state: ResearchState) -> dict[str, Any]:
    macro_hint = "Fed rates, US tariffs, DOJ/FTC/SEC" if state["market"] == "US" else "RBI policy, INR, SEBI/CCI"
    prompt = f"""You are a senior equity research planner analyzing {state['company_name']} ({state['ticker']}, market: {state['market']}) as of {state['today']}.
Quantitative DCF model context: {state['dcf_context']}

Return ONLY a valid JSON object with two keys:
1. "rag_queries": a list of 4 concise queries to search the company's regulatory filings (10-K / 10-Q / Annual Report) for moats/R&D, geographic revenue & supply chain, debt/macro sensitivity, and legal/governance risks.
2. "web_queries": a list of 3 concise queries to search recent news & web for latest quarterly earnings/guidance, recent catalysts, and {macro_hint} developments.

Return ONLY valid JSON, no prose."""

    raw, provider = _call_llm(
        prompt,
        state["api_keys"],
        stage="planner",
        ticker=state["ticker"],
        market=state["market"],
        run_id=state["run_id"],
        iteration=state["iteration"],
        temperature=0.1,
    )
    rag_queries: list[str] = []
    web_queries: list[str] = []
    try:
        parsed = _parse_json_block(raw)
        if isinstance(parsed, dict):
            rag_queries = [str(q) for q in (parsed.get("rag_queries") or [])[:4]]
            web_queries = [str(q) for q in (parsed.get("web_queries") or [])[:3]]
    except Exception:
        pass

    if not rag_queries:
        rag_queries = [
            f"{state['company_name']} competitive moats R&D growth drivers",
            f"{state['company_name']} geographic revenue supply chain tariff risk",
            f"{state['company_name']} debt interest rate foreign exchange sensitivity",
            f"{state['company_name']} legal antitrust regulatory governance SBC",
        ]
    if not web_queries:
        web_queries = [
            f"{state['company_name']} {state['ticker']} latest quarterly earnings guidance",
            f"{state['company_name']} {macro_hint} news",
            f"{state['company_name']} antitrust lawsuit regulatory update",
        ]
    _run_cfg = state.get("run_cfg") or {}
    _run_id = state.get("run_id") or _run_cfg.get("run_id", "")
    _ticker = state.get("ticker", "")
    _market = state.get("market") or _run_cfg.get("market", "US")

    print(
        f"[PLANNER] run_id={_run_id} ticker={_ticker} market={_market} "
        f"rag_queries={rag_queries} | web_queries={web_queries}",
        flush=True,
    )
    return {"rag_queries": rag_queries, "web_queries": web_queries, "provider_used": provider}


# --------------------------------------------------------------------------- #
# Stage 2: Researcher Node (Supabase RAG + ddgs Web/News + DCF Sensitivity Tool)
# --------------------------------------------------------------------------- #
def researcher_node(state: ResearchState) -> dict[str, Any]:
    keys = state["api_keys"]
    sb_url = keys.get("SUPABASE_URL") or os.environ.get("SUPABASE_URL")
    sb_key = keys.get("SUPABASE_KEY") or os.environ.get("SUPABASE_KEY")
    g_key = keys.get("GOOGLE_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    ua = keys.get("SEC_EDGAR_USER_AGENT") or os.environ.get("SEC_EDGAR_USER_AGENT")

    # 1. Deterministic DCF Sensitivity Tool (runs once on iteration 0)
    sens = state.get("sensitivity_report") or {}
    if state["iteration"] == 0 and not sens:
        try:
            sens = run_dcf_sensitivity(state.get("market_data"), state.get("run_cfg"))
        except Exception:
            sens = {}

    # 2. Supabase Filing RAG (US auto-ingests 10-K/10-Q; India queries any pre-indexed PDFs)
    chunks = list(state.get("retrieved_chunks") or [])
    if sb_url and sb_key and g_key:
        if state["iteration"] == 0 and state["market"] == "US":
            ingest_res = ingest_us_sec_filings(
                ticker=state["ticker"],
                supabase_url=sb_url,
                supabase_key=sb_key,
                google_api_key=g_key,
                edgar_user_agent=ua,
                run_id=state["run_id"],
            )
            print("INGEST_DEBUG:", ingest_res)

        seen_ids = {c.get("id") for c in chunks if c.get("id") is not None}
        active_rag_queries = (
            state["critique_rag_gaps"]
            if state["iteration"] > 0 and state["critique_rag_gaps"]
            else state["rag_queries"]
        )
        for q in active_rag_queries:
            try:
                hits = retrieve_chunks(
                    ticker=state["ticker"],
                    query=q,
                    top_k=4,
                    supabase_url=sb_url,
                    supabase_key=sb_key,
                    google_api_key=g_key,
                    run_id=state["run_id"],
                    market=state["market"],
                )
                for h in hits:
                    if h.get("id") not in seen_ids:
                        seen_ids.add(h.get("id"))
                        chunks.append(h)
            except Exception:
                continue

    # 3. Live Web & News Search Tool (`ddgs`)
    web_hits = list(state.get("web_results") or [])
    seen_urls = {w.get("url") for w in web_hits if w.get("url")}
    active_web_queries = (
        state["critique_web_gaps"]
        if state["iteration"] > 0 and state["critique_web_gaps"]
        else state["web_queries"]
    )
    for idx, q in enumerate(active_web_queries):
        try:
            results = (
                search_news(q, market=state["market"], max_results=4)
                if idx == 0 and state["iteration"] == 0
                else search_web(q, market=state["market"], max_results=3)
            )
            for r in results:
                url = r.get("url")
                if url and url not in seen_urls:
                    seen_urls.add(url)
                    web_hits.append(r)
        except Exception:
            continue

    return {
        "retrieved_chunks": chunks[:16],
        "web_results": web_hits[:12],
        "sensitivity_report": sens,
    }


# --------------------------------------------------------------------------- #
# Stage 3: Critic & Synthesizer Node
# --------------------------------------------------------------------------- #
def critic_node(state: ResearchState) -> dict[str, Any]:
    mk = MARKET_PRESETS[state["market"]]
    chunks = state.get("retrieved_chunks") or []
    web_hits = state.get("web_results") or []
    sens_block = format_sensitivity_block(state.get("sensitivity_report") or {})

    # Optional single follow-up loop if evidence is thin on iteration 0
    if state["iteration"] == 0 and (len(chunks) + len(web_hits) < 6):
        gap_prompt = f"""We retrieved only {len(chunks)} filing excerpts and {len(web_hits)} web/news items for {state['company_name']}.
Return ONLY a JSON object with:
- "rag_gaps": up to 2 short filing search queries
- "web_gaps": up to 2 short web search queries for recent earnings, legal, or macro updates."""
        try:
            raw_gaps, _ = _call_llm(
                gap_prompt,
                state["api_keys"],
                stage="critic_gap_check",
                ticker=state["ticker"],
                market=state["market"],
                run_id=state["run_id"],
                iteration=state["iteration"],
                temperature=0.1,
                metadata={"rag_chunks": len(chunks), "web_sources": len(web_hits)},
            )
            parsed = _parse_json_block(raw_gaps)
            if isinstance(parsed, dict):
                r_gaps = [str(x) for x in (parsed.get("rag_gaps") or [])[:2]]
                w_gaps = [str(x) for x in (parsed.get("web_gaps") or [])[:2]]
                if r_gaps or w_gaps:
                    return {
                        "critique_rag_gaps": r_gaps,
                        "critique_web_gaps": w_gaps,
                        "iteration": 1,
                    }
        except Exception:
            pass

    filing_block = (
        "\n\n".join(
            f"[{c['filing_type']} {c['filing_date']} | {c['section']}]: {c['content'][:800]}"
            for c in chunks
        )
        if chunks
        else "No indexed filing excerpts available for this ticker."
    )

    web_block = (
        "\n\n".join(
            f"[{w.get('source') or 'Web'} {w.get('date') or ''}] {w['title']}: {w['snippet']}"
            for w in web_hits
        )
        if web_hits
        else "No live web/news results retrieved."
    )

    synth_prompt = f"""You are a senior equity research analyst. Produce a decision-oriented investment brief on {state['company_name']} ({state['ticker']}) as of {state['today']}.
{mk['research_note']}

Our quantitative model (FCFE DCF with Monte Carlo) reports: {state['dcf_context']}
{sens_block}

Treat the quantitative model as one input. In the Verdict, state whether you agree or disagree with it and why, and use the exact Bear/Base/Bull price targets computed above when available.

INDEXED REGULATORY FILINGS (Supabase RAG):
{filing_block}

LIVE WEB & NEWS EVIDENCE:
{web_block}

If a figure is unavailable in the evidence, say so rather than inventing it.
HARD LIMIT: 500 words maximum. No preamble, no disclaimers.

Use exactly these bold markdown headings, in this order:
**1. Snapshot**
**2. Technology & Innovation**
**3. Geopolitics & Supply Chain**
**4. Macro Sensitivity**
**5. Legal & Regulatory**
**6. Management & Governance**
**7. Verdict** (Rating Buy/Hold/Avoid with confidence Low/Med/High; bull/base/bear case one line each with exact price target and probability; top 3 catalysts; top 3 risks; what to monitor next quarter)

Style: direct, quantified, bullets. Put the single most important insight in bold. Cite filings or news inline in brackets, e.g. {mk['cite_example']}."""

    brief, provider = _call_llm(
        synth_prompt,
        state["api_keys"],
        stage="critic_synthesis",
        ticker=state["ticker"],
        market=state["market"],
        run_id=state["run_id"],
        iteration=state["iteration"],
        temperature=0.25,
        metadata={
            "rag_chunks": len(chunks),
            "web_sources": len(web_hits),
            "has_sensitivity": bool(sens_block),
        },
    )

    # Append filing + web source footnotes
    seen_filings: list[str] = []
    for c in chunks:
        label = f"{c['filing_type']} ({c['filing_date']}, {c['section']})"
        if label not in seen_filings:
            seen_filings.append(label)
    if seen_filings:
        brief += "\n\n**Indexed Filings:** " + " · ".join(seen_filings[:5])

    web_links: list[str] = []
    for w in web_hits[:5]:
        if w.get("url"):
            label = (w.get("source") or w["title"])[:45]
            web_links.append(f"[{label}]({w['url']})")
    if web_links:
        brief += "\n\n**Live Web & News Sources:** " + " · ".join(web_links)

    return {
        "draft_brief": brief,
        "critique_rag_gaps": [],
        "critique_web_gaps": [],
        "iteration": state["iteration"] + 1,
        "provider_used": provider,
    }


def _should_loop(state: ResearchState) -> str:
    has_gaps = bool(state.get("critique_rag_gaps") or state.get("critique_web_gaps"))
    if has_gaps and state.get("iteration", 0) <= 1:
        return "researcher"
    return END


def _build_graph():
    g = StateGraph(ResearchState)
    g.add_node("planner", planner_node)
    g.add_node("researcher", researcher_node)
    g.add_node("critic", critic_node)
    g.set_entry_point("planner")
    g.add_edge("planner", "researcher")
    g.add_edge("researcher", "critic")
    g.add_conditional_edges("critic", _should_loop, {"researcher": "researcher", END: END})
    return g.compile()


_AGENT_GRAPH = _build_graph()


def fetch_agentic_stock_analysis(
    ticker: str,
    company_name: str | None = None,
    dcf_context: str = "",
    model: str | None = None,
    market: str = "US",
    openai_model: str | None = None,
    order: list[str] | None = None,
    api_keys: dict[str, str | None] | None = None,
    market_data: dict[str, Any] | None = None,
    run_cfg: dict[str, Any] | None = None,
):
    """Matches ExpectationInvesting_Code.evaluate_stock's `ai_fetcher` contract
    (plus optional `market_data` and `run_cfg` for the Phase 4 DCF Sensitivity Tool).
    Returns (text | None, error | None, provider | None, note | None).
    """
    keys = dict(api_keys or {})
    has_llm = bool(
        keys.get("GOOGLE_API_KEY")
        or os.environ.get("GOOGLE_API_KEY")
        or keys.get("GROQ_API_KEY")
        or os.environ.get("GROQ_API_KEY")
    )
    if not has_llm:
        return fetch_genai_stock_analysis(
            ticker,
            company_name=company_name,
            dcf_context=dcf_context,
            model=model,
            market=market,
            openai_model=openai_model,
            order=order,
            api_keys=keys,
        )

    today = datetime.now(ZoneInfo(MARKET_PRESETS[market]["timezone"])).strftime("%d %b %Y")
    initial_state: ResearchState = {
        "run_id": str(uuid.uuid4()),
        "ticker": ticker,
        "company_name": company_name or ticker,
        "market": market,
        "dcf_context": dcf_context,
        "today": today,
        "rag_queries": [],
        "web_queries": [],
        "retrieved_chunks": [],
        "web_results": [],
        "sensitivity_report": {},
        "draft_brief": "",
        "critique_rag_gaps": [],
        "critique_web_gaps": [],
        "iteration": 0,
        "provider_used": "",
        "api_keys": keys,
        "market_data": market_data,
        "run_cfg": run_cfg,
    }

    try:
        final_state = _AGENT_GRAPH.invoke(initial_state)
        brief = final_state.get("draft_brief", "").strip()
        if not brief:
            raise RuntimeError("Agent returned an empty brief.")
        chunk_count = len(final_state.get("retrieved_chunks") or [])
        web_count = len(final_state.get("web_results") or [])
        has_sens = bool(final_state.get("sensitivity_report"))
        parts = [f"{chunk_count} filing excerpts", f"{web_count} web/news sources"]
        if has_sens:
            parts.append("exact DCF Bear/Base/Bull scenarios")
        note = "Agentic research synthesized " + ", ".join(parts) + "."
        return brief, None, final_state.get("provider_used") or "Agentic RAG + Tools", note
    except Exception as e:
        return None, f"Agentic research failed: {type(e).__name__}: {str(e)[:300]}", None, None
