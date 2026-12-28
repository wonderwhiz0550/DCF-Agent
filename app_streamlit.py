import os

import numpy as np
import streamlit as st

from ExpectationInvesting_Code import (
    MARKET_PRESETS,
    config,
    evaluate_stock,
    fetch_market_data,
)
from admin_page import render_admin_dashboard
from agentic_research import fetch_agentic_stock_analysis
from telemetry import log_llm_call

try:
    import plotly.graph_objects as go
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False

st.set_page_config(page_title="Stock Valuation Tool", layout="wide")

# Custom CSS (unchanged)
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;500;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
        background: linear-gradient(to right, #232526, #414345);
        color: #ffffff;
    }

    .stTabs [role="tab"] {
        background-color: #2a2d34;
        color: #ffffff;
        padding: 10px;
        border-radius: 10px 10px 0 0;
        margin-right: 2px;
    }

    .stTabs [role="tab"][aria-selected="true"] {
        background: #1f77b4;
        font-weight: bold;
        color: white;
    }

    .stButton>button {
        background-color: #1f77b4;
        color: white;
        border-radius: 8px;
        padding: 0.5rem 1.5rem;
    }

    .stButton>button:hover {
        background-color: #145374;
    }

    .metric-style div {
        font-size: 1.3rem !important;
        color: #FFFFFF !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _get_secret(name):
    """Streamlit secrets first, then environment variables."""
    try:
        val = st.secrets[name]
    except Exception:
        val = os.environ.get(name)
    return val or None


# Hidden admin route: visit https://<your-app>.streamlit.app/?view=admin
if st.query_params.get("view") == "admin":
    render_admin_dashboard(
        admin_password=_get_secret("ADMIN_PASSWORD"),
        supabase_url=_get_secret("SUPABASE_URL"),
        supabase_key=_get_secret("SUPABASE_KEY"),
    )
    st.stop()


@st.cache_data(ttl=1800, show_spinner=False)
def cached_market_data(ticker, market="US"):
    return fetch_market_data(ticker, market=market)


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def _cached_ai_call(
    ticker,
    company_name,
    dcf_context,
    model,
    market,
    openai_model,
    order_tuple,
    _api_keys,
    _market_data,
    _run_cfg,
    _cache_probe,
):
    _cache_probe["fresh"] = True
    text, err, provider, note = fetch_agentic_stock_analysis(
        ticker,
        company_name=company_name,
        dcf_context=dcf_context,
        model=model,
        market=market,
        openai_model=openai_model,
        order=list(order_tuple),
        api_keys=_api_keys,
        market_data=_market_data,
        run_cfg=_run_cfg,
    )
    if text is None:
        raise RuntimeError(err or "No AI provider available")
    return text, provider, note


def make_cached_ai_fetcher(current_run_cfg):
    """Returns an ai_fetcher bound to `current_run_cfg` and cached market data for Phase 4 tools."""
    def _fetcher(ticker, company_name, dcf_context, model, market, openai_model=None, order=None, api_keys=None):
        try:
            mdata = cached_market_data(ticker, market=market)
        except Exception:
            mdata = None
        enriched_keys = {
            **(api_keys or {}),
            "GROQ_API_KEY": _get_secret("GROQ_API_KEY"),
            "SUPABASE_URL": _get_secret("SUPABASE_URL"),
            "SUPABASE_KEY": _get_secret("SUPABASE_KEY"),
            "SEC_EDGAR_USER_AGENT": _get_secret("SEC_EDGAR_USER_AGENT"),
            "GEMINI_MODEL": _get_secret("GEMINI_MODEL"),
            "GROQ_MODEL": _get_secret("GROQ_MODEL"),
        }
        cache_probe = {"fresh": False}
        try:
            text, provider, note = _cached_ai_call(
                ticker,
                company_name,
                dcf_context,
                model,
                market,
                openai_model,
                tuple(order or config["ai_provider_order"]),
                enriched_keys,
                mdata,
                current_run_cfg,
                cache_probe,
            )
            if not cache_probe["fresh"]:
                log_llm_call(
                    stage="cache_hit",
                    provider="cache",
                    model="st.cache_data",
                    ticker=ticker,
                    market=market,
                    status="success",
                    metadata={"ttl_hours": 6},
                    supabase_url=enriched_keys.get("SUPABASE_URL"),
                    supabase_key=enriched_keys.get("SUPABASE_KEY"),
                )
            return text, None, provider, note
        except Exception as e:
            return None, str(e), None, None
    return _fetcher


def format_large_number(number, sym="$"):
    if abs(number) >= 1_000_000_000_000:
        return f"{sym}{number / 1_000_000_000_000:.2f}T"
    if abs(number) >= 1_000_000_000:
        return f"{sym}{number / 1_000_000_000:.2f}B"
    if abs(number) >= 1_000_000:
        return f"{sym}{number / 1_000_000:.2f}M"
    return f"{sym}{number:,.0f}"


def render_plotly_histogram(result):
    prices = result["simulated_prices"]
    p1, p99 = np.percentile(prices, [1, 99])
    shown = prices[(prices >= p1) & (prices <= p99)]

    sym = result["currency_symbol"]
    stock_price = result["stock_price"]
    median_price = result["median_simulated_price"]
    lo, hi = result["ci_lower"], result["ci_upper"]
    conf = result["confidence_level"]

    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=shown,
            nbinsx=50,
            marker_color="#38bdf8",
            marker_line_color="#0f172a",
            marker_line_width=1,
            opacity=0.82,
            hovertemplate=f"Intrinsic Value: {sym}%{{x:,.2f}}<br>Simulations: %{{y}}<extra></extra>",
            name="Simulated Values",
        )
    )
    fig.add_vline(
        x=stock_price,
        line_width=2,
        line_dash="dash",
        line_color="#f87171",
        annotation_text=f"Market ({sym}{stock_price:,.2f})",
        annotation_position="top left",
        annotation_font_color="#f87171",
    )
    fig.add_vline(
        x=median_price,
        line_width=2,
        line_dash="dash",
        line_color="#4ade80",
        annotation_text=f"Median ({sym}{median_price:,.2f})",
        annotation_position="top right",
        annotation_font_color="#4ade80",
    )
    norm_base = result.get("normalized_base_case_price")
    if (
        result.get("capex_cycle_flagged")
        and not result.get("capex_normalized_applied")
        and norm_base is not None
        and np.isfinite(norm_base)
        and norm_base > 0
    ):
        fig.add_vline(
            x=norm_base,
            line_width=2,
            line_dash="dot",
            line_color="#fbbf24",
            annotation_text=f"Norm. CapEx ({sym}{norm_base:,.0f})",
            annotation_position="bottom left",
            annotation_font_color="#fbbf24",
        )
    fig.add_vrect(
        x0=lo,
        x1=hi,
        fillcolor="rgba(148, 163, 184, 0.12)",
        line_width=0,
        annotation_text=f"{conf:.0%} CI ({sym}{lo:,.0f} - {sym}{hi:,.0f})",
        annotation_position="bottom right",
        annotation_font_color="#cbd5e1",
    )
    fig.update_layout(
        title=f"Monte Carlo Valuation for {result['ticker']} ({len(prices):,} simulations)",
        xaxis_title=f"Intrinsic Value per Share ({sym})",
        yaxis_title="Frequency",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 23, 42, 0.45)",
        margin=dict(l=20, r=20, t=50, b=40),
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True)


def _render_capex_diagnostics(result, sym):
    """Displays CapEx-cycle diagnostics prominently when flagged, or inside an expander otherwise."""
    ocf = result.get("ocf")
    capex = result.get("capex")
    da = result.get("da")
    capex_to_da = result.get("capex_to_da")
    if ocf is None and capex is None and da is None:
        return

    flagged = bool(result.get("capex_cycle_flagged"))
    applied = bool(result.get("capex_normalized_applied"))
    ocf_m = result.get("ocf_margin")
    capex_int = result.get("capex_intensity")
    hist_m = result.get("hist_fcf_margin")
    oe = result.get("owner_earnings")
    oe_m = result.get("owner_earnings_margin")
    sug_m = result.get("suggested_target_fcf_margin")
    norm_base = result.get("normalized_base_case_price")
    norm_ig = result.get("normalized_implied_growth_rate")

    def _draw_body():
        c = st.columns(4)
        with c[0]:
            st.metric(
                "🏗️ CapEx / D&A",
                f"{capex_to_da:.2f}x" if capex_to_da is not None else "n/a",
                delta=f"{capex_int:.1%} of rev" if capex_int is not None else None,
                delta_color="off",
                help="CapEx >= 1.5x D&A typically indicates an active growth-investment buildout.",
            )
        with c[1]:
            st.metric(
                "💵 OCF Margin",
                f"{ocf_m:.1%}" if ocf_m is not None else "n/a",
                delta=f"vs {result['fcf_margin']:.1%} FCF",
                delta_color="off",
            )
        with c[2]:
            st.metric(
                "📊 Hist. FCF Margin",
                f"{hist_m:.1%}" if hist_m is not None else "n/a",
                delta=f"OE: {oe_m:.1%}" if oe_m is not None else None,
                delta_color="off",
                help="Median annual historical FCF margin; OE = (OCF − D&A) / Revenue.",
            )
        with c[3]:
            if applied:
                mf = result.get("margin_fade_years")
                st.metric(
                    "⚖️ CapEx Normalization",
                    f"{result['target_fcf_margin']:.1%}",
                    delta=f"Applied over {mf}y" if mf else "Applied",
                    delta_color="off",
                    help="Primary DCF & Monte Carlo are fading FCF margin to this steady-state bound.",
                )
            elif norm_base is not None:
                st.metric(
                    "⚖️ Normalized Base",
                    f"{sym}{norm_base:,.2f}",
                    delta=f"Implied g: {norm_ig:.1%}" if norm_ig is not None else None,
                    delta_color="off",
                    help=(
                        f"Side-by-side deterministic check fading FCF margin to conservative "
                        f"steady-state bound ({sug_m:.1%})."
                    ),
                )
            elif flagged:
                st.metric(
                    "⚖️ CapEx Normalization",
                    "Not Triggered",
                    delta="Hist. margin low",
                    delta_color="off",
                    help="Historical FCF margin does not support a meaningful steady-state uplift.",
                )
            else:
                st.metric(
                    "⚖️ Owner Earnings",
                    format_large_number(oe, sym) if oe is not None else "n/a",
                    delta=f"{oe_m:.1%} margin" if oe_m is not None else None,
                    delta_color="off",
                )

        parts = []
        if ocf is not None:
            parts.append(f"OCF: {format_large_number(ocf, sym)}")
        if capex is not None:
            parts.append(f"CapEx: {format_large_number(capex, sym)}")
        if da is not None:
            parts.append(f"D&A: {format_large_number(da, sym)}")
        if oe is not None:
            parts.append(f"Owner Earnings (OCF − D&A): {format_large_number(oe, sym)}")
        if parts:
            st.caption("  ·  ".join(parts))

    if flagged or applied:
        with st.container(border=True):
            st.markdown("##### 🏗️ CapEx-Cycle Diagnostics")
            _draw_body()
    else:
        with st.expander("🔍 Cash Flow & CapEx Quality Breakdown", expanded=False):
            _draw_body()


def render_results(result, status, plot_bytes):
    if status != "Success":
        st.error(status)
        return

    sym = result.get("currency_symbol", "$")
    name = result.get("company_name") or result.get("ticker", "")
    st.success(f"✅ Valuation Complete: {name}")

    intrinsic = result.get("median_simulated_price", result["mean_simulated_price"])

    cols = st.columns(3)
    with cols[0]:
        st.metric("📌 Current Price", f"{sym}{result['stock_price']:,.2f}")
        st.metric("📈 Revenue", format_large_number(result["revenue"], sym))
    with cols[1]:
        st.metric("💰 Intrinsic Value (median)", f"{sym}{intrinsic:,.2f}")
        fcf_label = "💸 FCF (after SBC)" if result.get("sbc_adjusted") else "💸 Free Cash Flow"
        st.metric(fcf_label, format_large_number(result["free_cash_flow"], sym))
    with cols[2]:
        st.metric("📊 Valuation", result["valuation_status"])
        st.metric("🧮 FCF Margin", f"{result['fcf_margin']:.2%}")

    cols2 = st.columns(4)
    with cols2[0]:
        st.metric("🎯 Chance value > price", f"{result['prob_undervalued']:.0%}")
    with cols2[1]:
        mos = result.get("margin_of_safety")
        st.metric("🛡️ Margin of Safety", f"{mos:.0%}" if mos is not None else "n/a")
    with cols2[2]:
        st.metric("📉 Cost of Equity", f"{result['discount_rate']:.2%}")
    with cols2[3]:
        ig = result.get("implied_growth_rate")
        gap = result.get("growth_gap")
        delta_str = f"{gap:+.1%} vs model" if gap is not None else None
        st.metric(
            "🔮 Market-Implied Growth",
            f"{ig:.1%}" if ig is not None else "n/a",
            delta=delta_str,
            help="High-growth-period revenue CAGR required for deterministic DCF to equal current market price.",
        )

    cl = int(round(result["confidence_level"] * 100))
    beta = f"{result['beta']:.2f}" if result["beta"] is not None else "n/a"
    cash_note = (
        f"  ·  Excess net cash: {sym}{result['excess_cash_per_share']:,.2f}/sh"
        if result.get("excess_cash_per_share", 0) > 0
        else ""
    )
    margin_note = ""
    if result.get("target_fcf_margin") is not None:
        mf = result.get("margin_fade_years")
        fade_lbl = f" over {mf}y" if mf else " in transition"
        auto_lbl = ", auto CapEx-norm" if result.get("capex_normalized_applied") else ""
        margin_note = f"  ·  Target FCF margin: {result['target_fcf_margin']:.1%}{fade_lbl}{auto_lbl}"
    st.caption(
        f"{cl}% simulated range: {sym}{result['ci_lower']:,.0f} to {sym}{result['ci_upper']:,.0f}  ·  "
        f"Base case: {sym}{result['base_case_price']:,.0f}  ·  "
        f"Growth used: {result['growth_used']:.1%}  ·  "
        f"Beta: {beta} ({result['beta_source']})  ·  "
        f"Data basis: {result['data_basis']}{cash_note}{margin_note}"
    )

    _render_capex_diagnostics(result, sym)

    for w in result.get("warnings", []):
        st.warning(w)

    if HAS_PLOTLY and result.get("simulated_prices") is not None:
        render_plotly_histogram(result)
    elif plot_bytes:
        st.image(plot_bytes, caption="📉 Monte Carlo Histogram", use_container_width=True)

    # GenAI multi-dimensional analysis
    if result.get("genai_analysis"):
        st.markdown("---")
        provider = result.get("genai_provider")
        header = f"### 🤖 Strategic Analysis ({provider})" if provider else "### 🤖 Strategic Analysis"
        st.markdown(header)
        if result.get("genai_note"):
            st.info(result["genai_note"])
        with st.container(border=True):
            st.markdown(result["genai_analysis"].replace("$", "\\$"))
    elif result.get("genai_error"):
        st.markdown("---")
        st.info(f"Strategic analysis unavailable: {result['genai_error']}")


# Title
st.markdown("<h1 style='text-align: center;'>📊 Stock Valuation Tool</h1>", unsafe_allow_html=True)

# Layout: Inputs | Outputs
left, right = st.columns([2, 3])

with left:
    with st.container(border=True):
        tabs = st.tabs(["🏢 Stock", "📈 Growth", "💸 Discount", "🎲 Simulation"])

        with tabs[0]:  # Stock
            market = st.radio(
                "Market",
                list(MARKET_PRESETS),
                format_func=lambda m: MARKET_PRESETS[m]["label"],
                horizontal=True,
            )
            preset = MARKET_PRESETS[market]
            default_ticker = "AAPL" if market == "US" else "TCS.NS"
            ticker = st.text_input("Stock Ticker", value=default_ticker, key=f"ticker_{market}")
            if market == "US":
                st.caption("Use Yahoo Finance symbols, e.g. AAPL, MSFT, BRK-B (BRK.B also works).")
            else:
                st.caption("NSE symbols; .NS is added automatically if you leave it off.")

            adjust_sbc = st.checkbox(
                "Deduct stock-based compensation from FCF",
                value=bool(config["adjust_for_sbc"]),
                help="Recommended for US tech and other companies with heavy share-based pay.",
            )
            include_excess_cash = st.checkbox(
                "Add balance-sheet excess net cash",
                value=bool(config["include_excess_cash"]),
                help="Adds max(cash & short-term investments - total debt, 0) per share to FCFE value.",
            )
            normalize_capex_cycle = st.checkbox(
                "Normalize peak CapEx cycles (auto-fade FCF margin)",
                value=bool(config.get("normalize_capex_cycle", False)),
                help=(
                    "When CapEx/D&A >= 1.5x, fades trough FCF margin toward a conservative steady-state "
                    "bound (capped at historical median FCF margin) inside the primary DCF & Monte Carlo."
                ),
            )
            capex_normalization_years = (
                st.slider(
                    "CapEx Normalization Window (Years)",
                    2,
                    10,
                    int(config.get("capex_normalization_years", 5)),
                    help="Number of years (Years 1..M) over which CapEx intensity normalizes.",
                )
                if normalize_capex_cycle
                else int(config.get("capex_normalization_years", 5))
            )

        with tabs[1]:  # Growth
            growth_source = st.radio(
                "Base growth source",
                ["user", "historical"],
                format_func=lambda x: "Slider below" if x == "user" else "Historical revenue CAGR (3y)",
                horizontal=True,
            )
            default_analyst_growth_rate = st.slider(
                "Analyst Growth Rate",
                0.01,
                0.25,
                float(preset["default_analyst_growth_rate"]),
                0.001,
                key=f"growth_{market}",
            )
            high_growth_period = st.slider("High Growth Period (Years)", 1, 15, int(config["high_growth_period"]))
            transition_period = st.slider("Transition Period (Years)", 1, 15, int(config["transition_period"]))
            terminal_growth_rate = st.slider(
                "Terminal Growth Rate",
                0.0,
                0.08,
                float(preset["terminal_growth_rate"]),
                0.001,
                key=f"tg_{market}",
            )
            fade_margin = st.checkbox(
                "Fade FCF margin manually",
                value=False,
                help="Linearly fades current FCF margin toward the target margin below.",
            )
            target_fcf_margin = None
            margin_fade_years = None
            if fade_margin:
                target_fcf_margin = st.slider("Target FCF Margin", 0.01, 0.50, 0.20, 0.005)
                fade_timing = st.radio(
                    "Margin fade timing",
                    ["transition", "near_term"],
                    format_func=lambda x: "During transition period" if x == "transition" else "Near-term (Years 1..M)",
                    horizontal=True,
                )
                if fade_timing == "near_term":
                    margin_fade_years = st.slider("Margin Fade Window (Years)", 1, 10, 5)
                if normalize_capex_cycle:
                    st.caption("Manual Target FCF Margin overrides auto CapEx-cycle normalization.")

        with tabs[2]:  # Discount
            risk_free_rate = st.slider(
                "Risk-Free Rate",
                0.0,
                0.12,
                float(preset["risk_free_rate"]),
                0.001,
                key=f"rfr_{market}",
            )
            equity_risk_premium = st.slider(
                "Equity Risk Premium (ERP)",
                0.02,
                0.10,
                float(preset["equity_risk_premium"]),
                0.001,
                key=f"erp_{market}",
                help="Implied market return = Risk-Free Rate + ERP. Prevents negative ERP in CAPM.",
            )
            st.caption(f"Implied Market Return: {risk_free_rate + equity_risk_premium:.1%}")
            default_discount_rate = st.slider(
                "Default Discount Rate (used if beta is unavailable)",
                0.05,
                0.20,
                float(preset["default_discount_rate"]),
                0.001,
                key=f"def_disc_{market}",
            )

        with tabs[3]:  # Simulation
            sensitivity_range = st.slider(
                "Sensitivity Range",
                0.001,
                0.10,
                float(config["sensitivity_range"]),
                0.001,
            )
            num_monte_carlo_sims = st.slider("Monte Carlo Simulations", 100, 20000, 10000, step=100)
            exit_multiple = st.slider("Exit Multiple (P/FCF)", 5, 40, int(config["exit_multiple"]))
            terminal_options = ["perpetual_growth", "exit_multiple"]
            terminal_method = st.radio(
                "Terminal Value Method",
                terminal_options,
                index=terminal_options.index(config["terminal_method"]),
            )
            reproducible = st.checkbox(
                "Reproducible simulation (fixed seed)",
                value=True,
                help="Uses a fixed random seed so identical inputs produce identical results and reuse cached AI briefs.",
            )

run_cfg = {
    **config,
    "market": market,
    "risk_free_rate": risk_free_rate,
    "equity_risk_premium": equity_risk_premium,
    "market_return": risk_free_rate + equity_risk_premium,
    "terminal_growth_rate": terminal_growth_rate,
    "default_discount_rate": default_discount_rate,
    "default_analyst_growth_rate": default_analyst_growth_rate,
    "high_growth_period": high_growth_period,
    "transition_period": transition_period,
    "target_fcf_margin": target_fcf_margin,
    "margin_fade_years": margin_fade_years,
    "normalize_capex_cycle": normalize_capex_cycle,
    "capex_normalization_years": int(capex_normalization_years),
    "sensitivity_range": sensitivity_range,
    "num_monte_carlo_sims": int(num_monte_carlo_sims),
    "terminal_method": terminal_method,
    "exit_multiple": exit_multiple,
    "growth_source": growth_source,
    "adjust_for_sbc": adjust_sbc,
    "include_excess_cash": include_excess_cash,
    "random_seed": 42 if reproducible else None,
    "google_api_key": _get_secret("GOOGLE_API_KEY"),
    "openai_api_key": _get_secret("OPENAI_API_KEY"),
}

with right:
    with st.container(border=True):
        if st.button("🚀 Run Valuation"):
            with st.spinner("Running Monte Carlo Simulation & Agentic RAG Research..."):
                st.session_state["last_run"] = evaluate_stock(
                    ticker,
                    run_cfg,
                    market_data_fetcher=cached_market_data,
                    ai_fetcher=make_cached_ai_fetcher(run_cfg),
                )

        last = st.session_state.get("last_run")
        if last:
            st.caption("Results reflect the settings at the time of the last run.")
            render_results(*last)
