"""
Phase 4: Free Web/News Search & Deterministic Valuation Sensitivity Tools.

Zero-cost, lightweight tools plugged into the Researcher node of `agentic_research.py`:
  1. `search_web` / `search_news` — uses `ddgs` (formerly `duckduckgo-search`) with
     polite backoff so rate limits never crash the agent.
  2. `run_dcf_sensitivity` — wraps `ExpectationInvesting_Code.dcf_per_share` and
     `solve_implied_growth` to generate exact, hallucination-free Bear / Base / Bull
     price targets and stress-test shocks for the Verdict section.
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np

from ExpectationInvesting_Code import (
    MARKET_PRESETS,
    config as DEFAULT_CONFIG,
    cost_of_equity,
    dcf_per_share,
    revenue_cagr,
    solve_implied_growth,
)


def _get_ddgs_class():
    """Supports both the current `ddgs` package and legacy `duckduckgo_search`."""
    try:
        from ddgs import DDGS
        return DDGS
    except ImportError:
        from duckduckgo_search import DDGS
        return DDGS


def search_web(
    query: str,
    market: str = "US",
    max_results: int = 4,
    timelimit: str | None = "y",
) -> list[dict[str, str]]:
    """Runs a free web search via `ddgs` (auto backend) with gentle retry."""
    region = "in-en" if market == "IN" else "us-en"
    DDGS = _get_ddgs_class()

    for attempt in range(2):
        try:
            results = DDGS().text(
                query,
                region=region,
                safesearch="moderate",
                timelimit=timelimit,
                max_results=max_results,
            )
            cleaned: list[dict[str, str]] = []
            for r in results or []:
                title = (r.get("title") or "").strip()
                href = (r.get("href") or r.get("url") or "").strip()
                body = (r.get("body") or r.get("snippet") or "").strip()
                if title and body:
                    cleaned.append({"title": title, "url": href, "snippet": body[:450], "type": "web"})
            return cleaned
        except Exception:
            if attempt == 0:
                time.sleep(1.2)
    return []


def search_news(
    query: str,
    market: str = "US",
    max_results: int = 5,
    timelimit: str | None = "m",
) -> list[dict[str, str]]:
    """Runs a free recent news search via `ddgs` for fresh earnings, macro, and legal catalysts."""
    region = "in-en" if market == "IN" else "us-en"
    DDGS = _get_ddgs_class()

    for attempt in range(2):
        try:
            results = DDGS().news(
                query,
                region=region,
                safesearch="moderate",
                timelimit=timelimit,
                max_results=max_results,
            )
            cleaned: list[dict[str, str]] = []
            for r in results or []:
                title = (r.get("title") or "").strip()
                url = (r.get("url") or r.get("href") or "").strip()
                body = (r.get("body") or r.get("snippet") or "").strip()
                date = (r.get("date") or "").strip()
                source = (r.get("source") or "").strip()
                if title and body:
                    cleaned.append(
                        {
                            "title": title,
                            "url": url,
                            "snippet": body[:450],
                            "date": date[:10],
                            "source": source,
                            "type": "news",
                        }
                    )
            return cleaned
        except Exception:
            if attempt == 0:
                time.sleep(1.2)
    return []


def run_dcf_sensitivity(
    market_data: dict[str, Any] | None,
    run_cfg: dict[str, Any] | None,
) -> dict[str, Any]:
    """Computes exact deterministic Bear / Base / Bull per-share valuations and
    stress-test shocks directly from `ExpectationInvesting_Code.dcf_per_share`.

    Returns a plain dict (or `{}` if required inputs are missing).
    """
    if not market_data:
        return {}

    cfg = {**DEFAULT_CONFIG, **(run_cfg or {})}
    market = cfg.get("market", "US")
    sym = MARKET_PRESETS.get(market, MARKET_PRESETS["US"])["currency_symbol"]

    price = market_data.get("price")
    revenue = market_data.get("revenue")
    fcf_reported = market_data.get("fcf")
    shares = market_data.get("shares")
    if not all(isinstance(v, (int, float)) and v > 0 for v in (price, revenue, shares)):
        return {}
    if not isinstance(fcf_reported, (int, float)):
        return {}

    sbc = market_data.get("sbc")
    fcf = (
        fcf_reported - sbc
        if cfg.get("adjust_for_sbc") and isinstance(sbc, (int, float)) and sbc > 0
        else fcf_reported
    )
    fcf_margin = fcf / revenue

    cash = market_data.get("cash")
    debt = market_data.get("total_debt")
    net_cash = (cash - debt) if (isinstance(cash, (int, float)) and isinstance(debt, (int, float))) else None
    excess_cash = max(net_cash, 0.0) if (cfg.get("include_excess_cash") and net_cash is not None) else 0.0
    excess_cash_ps = excess_cash / shares

    ke = cost_of_equity(market_data.get("beta"), cfg)
    hist_cagr = revenue_cagr(market_data.get("rev_history") or [])
    base_growth = (
        hist_cagr
        if cfg.get("growth_source") == "historical" and hist_cagr is not None
        else float(cfg["default_analyst_growth_rate"])
    )
    tg = min(float(cfg["terminal_growth_rate"]), ke - float(cfg["min_spread"]))
    mult = float(cfg["exit_multiple"])
    target_m = cfg.get("target_fcf_margin")
    if target_m is not None:
        target_m = float(target_m)

    def _eval(g: float, m: float, r: float, ex_mult: float) -> float:
        r_eff = max(r, 0.06)
        tg_eff = min(tg, r_eff - float(cfg["min_spread"]))
        tm_arr = np.array([max(target_m + (m - fcf_margin), 0.01)]) if target_m is not None else None
        val = dcf_per_share(
            revenue=revenue,
            margin=np.array([m]),
            g0=np.array([g]),
            r=np.array([r_eff]),
            tg=np.array([tg_eff]),
            mult=np.array([max(ex_mult, 4.0)]),
            shares=shares,
            cfg=cfg,
            target_margin=tm_arr,
            excess_cash_per_share=excess_cash_ps,
        )[0]
        return float(val)

    base_val = _eval(base_growth, fcf_margin, ke, mult)
    bull_val = _eval(base_growth + 0.03, fcf_margin * 1.10, ke - 0.0075, mult * 1.15)
    bear_val = _eval(max(base_growth - 0.03, -0.05), fcf_margin * 0.85, ke + 0.01, mult * 0.80)

    shocks = {
        "growth_plus_2pt": _eval(base_growth + 0.02, fcf_margin, ke, mult),
        "growth_minus_2pt": _eval(base_growth - 0.02, fcf_margin, ke, mult),
        "margin_minus_200bps": _eval(base_growth, fcf_margin - 0.02, ke, mult),
        "discount_rate_plus_100bps": _eval(base_growth, fcf_margin, ke + 0.01, mult),
    }

    implied_g = solve_implied_growth(
        stock_price=price,
        revenue=revenue,
        fcf_margin=fcf_margin,
        r=ke,
        tg=tg,
        mult=mult,
        shares=shares,
        cfg=cfg,
        target_margin=target_m,
        excess_cash_per_share=excess_cash_ps,
    )

    return {
        "currency": sym,
        "market_price": round(price, 2),
        "bear_case": round(bear_val, 2),
        "base_case": round(base_val, 2),
        "bull_case": round(bull_val, 2),
        "implied_growth_rate": round(implied_g, 4) if implied_g is not None else None,
        "assumptions": {
            "base_growth": round(base_growth, 4),
            "fcf_margin": round(fcf_margin, 4),
            "cost_of_equity": round(ke, 4),
            "exit_multiple": round(mult, 1),
        },
        "shocks": {k: round(v, 2) for k, v in shocks.items()},
    }


def format_sensitivity_block(sens: dict[str, Any]) -> str:
    """Formats DCF sensitivity output into a compact block for the Critic/Synthesizer prompt."""
    if not sens:
        return ""
    sym = sens["currency"]
    sh = sens["shocks"]
    ig = sens.get("implied_growth_rate")
    ig_str = f"{ig:.1%}" if ig is not None else "n/a"
    lines = [
        "DETERMINISTIC VALUATION SCENARIOS (computed from exact FCFE DCF engine — use these exact targets):",
        f"- Market Price: {sym}{sens['market_price']:,.2f} (Market-Implied Growth: {ig_str})",
        f"- Bear Case (-3% growth, -15% margin, +100bps Ke, -20% multiple): {sym}{sens['bear_case']:,.2f}",
        f"- Base Case (current model means): {sym}{sens['base_case']:,.2f}",
        f"- Bull Case (+3% growth, +10% margin, -75bps Ke, +15% multiple): {sym}{sens['bull_case']:,.2f}",
        (
            f"- Single-Factor Shocks: +2% growth -> {sym}{sh['growth_plus_2pt']:,.2f} | "
            f"-2% growth -> {sym}{sh['growth_minus_2pt']:,.2f} | "
            f"-200bps FCF margin -> {sym}{sh['margin_minus_200bps']:,.2f} | "
            f"+100bps discount rate -> {sym}{sh['discount_rate_plus_100bps']:,.2f}"
        ),
    ]
    return "\n".join(lines)
