"""
Phases 3 & 4: Three-Stage Agentic Research Workflow (Planner -> Researcher -> Critic)
with Supabase RAG + Live Web/News Search (`ddgs`) + CapEx-Aware Deterministic DCF Sensitivity
+ Fail-Safe LLM/Embedding Telemetry.

Drop-in replacement for `fetch_genai_stock_analysis()` in ExpectationInvesting_Code.py.
Uses LangGraph + Gemini 3.5 Flash Lite (primary) with Groq GPT-OSS 120B fallback.
"""
from __future__ import annotations

import inspect
import json
import os
import time
import uuid
from datetime import datetime
from typing import Any, TypedDict
from zoneinfo import ZoneInfo

import numpy as np
from langgraph.graph import END, StateGraph

import ExpectationInvesting_Code as _ei
from ExpectationInvesting_Code import (
    MARKET_PRESETS,
    cost_of_equity,
    dcf_per_share,
    fetch_genai_stock_analysis,
    revenue_cagr,
    solve_implied_growth,
)
from rag_store import ingest_us_sec_filings, retrieve_chunks
from telemetry import (
    extract_gemini_usage,
    extract_groq_usage,
    is_quota_error,
    log_llm_call,
)
from tools import search_news, search_web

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


def _ok(x: Any) -> bool:
    return x is not None and isinstance(x, (int, float, np.floating, np.integer)) and np.isfinite(x)


def _scale_margins(fcf_margin: float, factor: float, target_margin: float | None) -> tuple[float, float | None]:
    """Scales current and target FCF margins consistently with Monte Carlo sign handling."""
    if fcf_margin < 0 and target_margin is not None and target_margin > 0:
        m_scaled = fcf_margin * (2.0 - factor)
    else:
        m_scaled = fcf_margin * factor
    tm_scaled = (target_margin * factor) if target_margin is not None else None
    return m_scaled, tm_scaled


def _dcf_call(
    revenue: float,
    margin: float,
    g0: float,
    r: float,
    tg: float,
    mult: float,
    shares: float,
    cfg: dict[str, Any],
    *,
    target_margin: float | None,
    excess_cash_per_share: float,
    margin_fade_years: int | None,
) -> float:
    one = lambda x: np.array([float(x)])
    kwargs: dict[str, Any] = {
        "target_margin": one(target_margin) if target_margin is not None else None,
        "excess_cash_per_share": excess_cash_per_share,
    }
    if "margin_fade_years" in inspect.signature(dcf_per_share).parameters:
        kwargs["margin_fade_years"] = margin_fade_years
    return float(
        dcf_per_share(
            revenue,
            one(margin),
            one(g0),
            one(r),
            one(tg),
            one(mult),
            shares,
            cfg,
            **kwargs,
        )[0]
    )


def _solve_implied_call(
    price: float,
    revenue: float,
    fcf_margin: float,
    r: float,
    tg: float,
    mult: float,
    shares: float,
    cfg: dict[str, Any],
    *,
    target_margin: float | None,
    excess_cash_per_share: float,
    margin_fade_years: int | None,
) -> float | None:
    kwargs: dict[str, Any] = {
        "target_margin": target_margin,
        "excess_cash_per_share": excess_cash_per_share,
    }
    if "margin_fade_years" in inspect.signature(solve_implied_growth).parameters:
        kwargs["margin_fade_years"] = margin_fade_years
    return solve_implied_growth(
        price,
        revenue,
        fcf_margin,
        r,
        tg,
        mult,
        shares,
        cfg,
        **kwargs,
    )


def compute_dcf_sensitivity(
    market_data: dict[str, Any] | None,
    run_cfg: dict[str, Any] | None,
) -> dict[str, Any]:
    """Deterministic Bear/Base/Bull + Reverse DCF scenarios mirroring
    ExpectationInvesting_Code.evaluate_stock (including CapEx-cycle normalization,
    near-term margin fade, SBC adjustment, and excess net cash)."""
    if not market_data:
        return {}

    defaults = getattr(_ei, "_DEFAULTS", _ei.config)
    cfg = {**defaults, **(run_cfg or {})}
    market = cfg.get("market", "US")
    sym = MARKET_PRESETS.get(market, MARKET_PRESETS["US"])["currency_symbol"]

    price = market_data.get("price")
    revenue = market_data.get("revenue")
    fcf_reported = market_data.get("fcf")
    shares = market_data.get("shares")
    if not (_ok(price) and _ok(revenue) and _ok(fcf_reported) and _ok(shares)):
        return {}
    if revenue <= 0 or shares <= 0 or price <= 0:
        return {}

    sbc = market_data.get("sbc")
    fcf = float(fcf_reported)
    sbc_adjusted = False
    if cfg.get("adjust_for_sbc") and _ok(sbc) and sbc > 0:
        fcf = float(fcf_reported) - float(sbc)
        sbc_adjusted = True
    fcf_margin = fcf / float(revenue)

    cash = market_data.get("cash")
    total_debt = market_data.get("total_debt")
    excess_cash_per_share = 0.0
    if cfg.get("include_excess_cash") and _ok(cash) and _ok(total_debt):
        excess_cash_per_share = max(float(cash) - float(total_debt), 0.0) / float(shares)

    ke = cost_of_equity(market_data.get("beta"), cfg)
    hist_cagr = revenue_cagr(market_data.get("rev_history") or [])
    if cfg.get("growth_source") == "historical" and hist_cagr is not None:
        base_growth = hist_cagr
    else:
        base_growth = float(cfg["default_analyst_growth_rate"])

    # Mirror CapEx-cycle diagnostics from ExpectationInvesting_Code
    capex_diag_fn = getattr(_ei, "_capex_cycle_diagnostics", None)
    if callable(capex_diag_fn):
        capex_diag = capex_diag_fn(
            revenue=float(revenue),
            fcf_margin=fcf_margin,
            ocf=market_data.get("ocf"),
            capex=market_data.get("capex"),
            da=market_data.get("da"),
            fcf_margin_history=market_data.get("fcf_margin_history"),
            sbc=sbc,
            sbc_adjusted=sbc_adjusted,
            cfg=cfg,
        )
    else:
        capex_diag = {
            "ocf_margin": None,
            "capex_intensity": None,
            "capex_to_da": None,
            "hist_fcf_margin": None,
            "owner_earnings": None,
            "owner_earnings_margin": None,
            "capex_cycle_flagged": False,
            "suggested_target_fcf_margin": None,
        }

    user_tm = cfg.get("target_fcf_margin")
    target_margin = float(user_tm) if user_tm is not None else None
    margin_fade_years = cfg.get("margin_fade_years")
    norm_years = max(int(cfg.get("capex_normalization_years", 5)), 1)

    capex_normalized_applied = False
    if (
        cfg.get("normalize_capex_cycle")
        and target_margin is None
        and capex_diag["suggested_target_fcf_margin"] is not None
    ):
        target_margin = float(capex_diag["suggested_target_fcf_margin"])
        if margin_fade_years is None:
            margin_fade_years = norm_years
        capex_normalized_applied = True

    min_spread = float(cfg.get("min_spread", 0.02))
    tg_cfg = float(cfg["terminal_growth_rate"])
    mult_base = float(cfg["exit_multiple"])

    # Base Case (exact model means)
    tg_base = min(tg_cfg, ke - min_spread)
    base_val = _dcf_call(
        float(revenue),
        fcf_margin,
        base_growth,
        ke,
        tg_base,
        mult_base,
        float(shares),
        cfg,
        target_margin=target_margin,
        excess_cash_per_share=excess_cash_per_share,
        margin_fade_years=margin_fade_years,
    )

    # Bear Case: -3% growth, -15% margin, +100bps Ke, -20% multiple
    g_bear = max(base_growth - 0.03, -0.20)
    r_bear = min(ke + 0.01, 0.30)
    tg_bear = min(tg_cfg, r_bear - min_spread)
    m_bear, tm_bear = _scale_margins(fcf_margin, 0.85, target_margin)
    mult_bear = max(mult_base * 0.80, 3.0)
    bear_val = _dcf_call(
        float(revenue),
        m_bear,
        g_bear,
        r_bear,
        tg_bear,
        mult_bear,
        float(shares),
        cfg,
        target_margin=tm_bear,
        excess_cash_per_share=excess_cash_per_share,
        margin_fade_years=margin_fade_years,
    )

    # Bull Case: +3% growth, +10% margin, -75bps Ke, +15% multiple
    g_bull = min(base_growth + 0.03, 0.40)
    r_bull = max(ke - 0.0075, 0.06)
    tg_bull = min(tg_cfg, r_bull - min_spread)
    m_bull, tm_bull = _scale_margins(fcf_margin, 1.10, target_margin)
    mult_bull = min(mult_base * 1.15, 80.0)
    bull_val = _dcf_call(
        float(revenue),
        m_bull,
        g_bull,
        r_bull,
        tg_bull,
        mult_bull,
        float(shares),
        cfg,
        target_margin=tm_bull,
        excess_cash_per_share=excess_cash_per_share,
        margin_fade_years=margin_fade_years,
    )

    implied_growth = _solve_implied_call(
        float(price),
        float(revenue),
        fcf_margin,
        ke,
        tg_cfg,
        mult_base,
        float(shares),
        cfg,
        target_margin=target_margin,
        excess_cash_per_share=excess_cash_per_share,
        margin_fade_years=margin_fade_years,
    )

    # Side-by-side normalized CapEx check (when flagged but not enabled on primary DCF)
    norm_base = None
    norm_implied_growth = None
    sug_m = capex_diag["suggested_target_fcf_margin"]
    if capex_diag["capex_cycle_flagged"] and sug_m is not None:
        if capex_normalized_applied:
            norm_base = base_val
            norm_implied_growth = implied_growth
        else:
            norm_base = _dcf_call(
                float(revenue),
                fcf_margin,
                base_growth,
                ke,
                tg_base,
                mult_base,
                float(shares),
                cfg,
                target_margin=float(sug_m),
                excess_cash_per_share=excess_cash_per_share,
                margin_fade_years=norm_years,
            )
            norm_implied_growth = _solve_implied_call(
                float(price),
                float(revenue),
                fcf_margin,
                ke,
                tg_cfg,
                mult_base,
                float(shares),
                cfg,
                target_margin=float(sug_m),
                excess_cash_per_share=excess_cash_per_share,
                margin_fade_years=norm_years,
            )

    # Reference valuation at historical 3y revenue CAGR when user slider diverges materially
    hist_growth_base = None
    if hist_cagr is not None and abs(hist_cagr - base_growth) > 0.05:
        hist_growth_base = _dcf_call(
            float(revenue),
            fcf_margin,
            hist_cagr,
            ke,
            tg_base,
            mult_base,
            float(shares),
            cfg,
            target_margin=target_margin,
            excess_cash_per_share=excess_cash_per_share,
            margin_fade_years=margin_fade_years,
        )

    return {
        "currency_symbol": sym,
        "price": float(price),
        "ke": ke,
        "base_growth": base_growth,
        "hist_revenue_cagr": hist_cagr,
        "fcf_margin": fcf_margin,
        "target_fcf_margin": target_margin,
        "margin_fade_years": margin_fade_years,
        "exit_multiple": mult_base,
        "terminal_method": cfg.get("terminal_method", "exit_multiple"),
        "bear_case": bear_val,
        "base_case": base_val,
        "bull_case": bull_val,
        "implied_growth": implied_growth,
        "hist_growth_base": hist_growth_base,
        "capex_cycle_flagged": capex_diag["capex_cycle_flagged"],
        "capex_normalized_applied": capex_normalized_applied,
        "capex_to_da": capex_diag["capex_to_da"],
        "capex_intensity": capex_diag["capex_intensity"],
        "ocf_margin": capex_diag["ocf_margin"],
        "hist_fcf_margin": capex_diag["hist_fcf_margin"],
        "suggested_target_fcf_margin": sug_m,
        "norm_years": norm_years,
        "normalized_base_case": norm_base,
        "normalized_implied_growth": norm_implied_growth,
    }


def format_dcf_sensitivity_block(sens: dict[str, Any]) -> str:
    """Formats deterministic DCF scenarios & CapEx diagnostics cleanly for the Critic prompt."""
    if not sens or not _ok(sens.get("base_case")):
        return ""

    sym = sens["currency_symbol"]
    tm = sens.get("target_fcf_margin")
    mf = sens.get("margin_fade_years")
    if tm is not None:
        margin_desc = (
            f"FCF margin {sens['fcf_margin']:.1%} fading to {tm:.1%} over {mf}y"
            if mf
            else f"FCF margin {sens['fcf_margin']:.1%} fading to {tm:.1%} in transition"
        )
    else:
        margin_desc = f"constant FCF margin {sens['fcf_margin']:.1%}"

    ig = sens.get("implied_growth")
    ig_str = f"{ig:.1%}" if _ok(ig) else "n/a"

    lines = [
        "DETERMINISTIC DCF SCENARIO TOOL (exact outputs aligned with active UI settings):",
        f"- Active Assumptions: Growth {sens['base_growth']:.1%}, Ke {sens['ke']:.2%}, "
        f"{margin_desc}, Exit Multiple {sens['exit_multiple']:.0f}x ({sens['terminal_method']}).",
        f"- Market-Implied Growth (Reverse DCF): {ig_str} (to justify market price {sym}{sens['price']:,.2f}).",
        f"- Bear Case: {sym}{sens['bear_case']:,.2f} (-3% growth, -15% margin, +100bps Ke, -20% multiple).",
        f"- Base Case: {sym}{sens['base_case']:,.2f} (exact active model means).",
        f"- Bull Case: {sym}{sens['bull_case']:,.2f} (+3% growth, +10% margin, -75bps Ke, +15% multiple).",
    ]

    if _ok(sens.get("hist_growth_base")) and _ok(sens.get("hist_revenue_cagr")):
        lines.append(
            f"- Growth Slider Reference: Historical 3y revenue CAGR is {sens['hist_revenue_cagr']:.1%} "
            f"(vs active growth input {sens['base_growth']:.1%}); at historical CAGR with active margin "
            f"assumptions, deterministic Base Case is {sym}{sens['hist_growth_base']:,.2f}."
        )

    if sens.get("capex_cycle_flagged"):
        parts = [f"CapEx/D&A = {sens['capex_to_da']:.2f}x"]
        if _ok(sens.get("capex_intensity")):
            parts.append(f"CapEx = {sens['capex_intensity']:.1%} of revenue")
        if _ok(sens.get("ocf_margin")):
            parts.append(f"OCF margin = {sens['ocf_margin']:.1%}")
        if _ok(sens.get("hist_fcf_margin")):
            parts.append(f"Historical median FCF margin = {sens['hist_fcf_margin']:.1%}")
        capex_line = "- CapEx-Cycle Diagnostics: " + "; ".join(parts) + "."
        if sens.get("capex_normalized_applied"):
            capex_line += " (CapEx normalization IS already reflected in Bear/Base/Bull and Market-Implied Growth above.)"
        elif _ok(sens.get("normalized_base_case")) and _ok(sens.get("suggested_target_fcf_margin")):
            nig = sens.get("normalized_implied_growth")
            nig_str = f", normalized implied growth {nig:.1%}" if _ok(nig) else ""
            capex_line += (
                f" Side-by-side normalized check (fading FCF margin to {sens['suggested_target_fcf_margin']:.1%} "
                f"over {sens['norm_years']}y): Base {sym}{sens['normalized_base_case']:,.2f}{nig_str}."
            )
        lines.append(capex_line)

    return "\n".join(lines)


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
    capex_hint = (
        " Note: the DCF context flags a heavy CapEx cycle, so dedicate at least one filing query and one web query "
        "to CapEx guidance, depreciation/gross-margin trajectory, backlog/RPO, and return on invested capital (ROIC)."
        if "heavy CapEx cycle" in (state.get("dcf_context") or "")
        else ""
    )
    prompt = f"""You are a senior equity research planner analyzing {state['company_name']} ({state['ticker']}, market: {state['market']}) as of {state['today']}.
Quantitative DCF model context: {state['dcf_context']}{capex_hint}

Return ONLY a valid JSON object with two keys:
1. "rag_queries": a list of 4 concise queries to search the company's regulatory filings (10-K / 10-Q / Annual Report) for moats/R&D, geographic revenue & supply chain, debt/macro/CapEx sensitivity, and legal/governance risks.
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
            f"{state['company_name']} capital expenditure depreciation margin debt sensitivity",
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

    # 1. Deterministic DCF Sensitivity Tool (aligned with ExpectationInvesting_Code)
    sens = state.get("sensitivity_report") or {}
    if state["iteration"] == 0 and not sens:
        try:
            sens = compute_dcf_sensitivity(state.get("market_data"), state.get("run_cfg"))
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
    sens_block = format_dcf_sensitivity_block(state.get("sensitivity_report") or {})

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

NUMERICAL & VALUATION DISCIPLINE:
- Copy exact figures (Market-Implied Growth, CapEx/D&A, CapEx % of revenue, and Bear/Base/Bull price targets) verbatim from the quantitative blocks above—never mix up CapEx % of revenue with CapEx/D&A.
- Treat the quantitative model as one input. In the Verdict, state whether you agree or disagree with it and why, noting if the active growth input differs materially from historical/consensus revenue growth.
- If a heavy CapEx cycle (CapEx/D&A >= 1.5x) is flagged, explicitly evaluate whether elevated CapEx represents high-ROIC growth investment (supported by backlog/OCF) or structural capital intensity before concluding on valuation.

INDEXED REGULATORY FILINGS (Supabase RAG):
{filing_block}

LIVE WEB & NEWS EVIDENCE:
{web_block}

If a figure is unavailable in the evidence, say so rather than inventing it.
HARD LIMIT: 500 words maximum. No preamble, no disclaimers.

Use exactly these bold markdown headings, in this order:
**1. Verdict** (Rating Buy/Hold/Avoid with confidence Low/Med/High; bull/base/bear case one line each with exact price target and probability; top 3 catalysts; top 3 risks; what to monitor next quarter)
**2. Snapshot**
**3. Technology & Innovation**
**4. Geopolitics & Supply Chain**
**5. Macro Sensitivity**
**6. Legal & Regulatory**
**7. Management & Governance**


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
