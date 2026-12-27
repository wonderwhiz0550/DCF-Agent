"""
Hidden Admin & Observability Dashboard (`?view=admin`).

Protected by `ADMIN_PASSWORD` in Streamlit Secrets using constant-time
comparison (`hmac.compare_digest`). Reads telemetry from `public.llm_usage_logs`
and RAG inventory stats from `public.filings_metadata` / `public.filing_chunks`.
"""
from __future__ import annotations

import hmac
from datetime import datetime, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import plotly.express as px
import streamlit as st
from supabase import Client, create_client


import streamlit as st
from supabase import create_client

if st.button("Test Telemetry Insert"):
    url = st.secrets.get("SUPABASE_URL")
    key = st.secrets.get("SUPABASE_KEY")
    st.write("URL set:", bool(url), "| Key set:", bool(key))
    try:
        sb = create_client(url, key)
        res = sb.table("llm_usage_logs").insert({
            "stage": "debug_test",
            "provider": "manual",
            "model": "test",
            "ticker": "TEST",
            "market": "US",
            "status": "success",
        }).execute()
        st.success(f"Insert OK: {res.data}")
    except Exception as e:
        st.error(f"{type(e).__name__}: {e}")




_NUMERIC_COLS = (
    "input_tokens",
    "output_tokens",
    "reasoning_tokens",
    "total_tokens",
    "latency_ms",
    "iteration",
)


def _get_sb_client(supabase_url: str | None, supabase_key: str | None) -> Client | None:
    if not supabase_url or not supabase_key:
        return None
    return create_client(supabase_url, supabase_key)


def prepare_logs_dataframe(rows: list[dict[str, Any]], tz_name: str = "Asia/Kolkata") -> pd.DataFrame:
    """Normalizes raw Supabase log rows into a typed DataFrame for metrics & charts."""
    if not rows:
        return pd.DataFrame(
            columns=[
                "id", "created_at", "local_ts", "local_date", "run_id", "ticker", "market",
                "stage", "provider", "model", "is_fallback", "iteration",
                "input_tokens", "output_tokens", "reasoning_tokens", "total_tokens",
                "tokens_estimated", "latency_ms", "status", "error_msg", "metadata",
            ]
        )

    df = pd.DataFrame(rows)
    for col in _NUMERIC_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
        else:
            df[col] = 0

    for bool_col in ("is_fallback", "tokens_estimated"):
        if bool_col in df.columns:
            df[bool_col] = df[bool_col].fillna(False).astype(bool)
        else:
            df[bool_col] = False

    for str_col in ("ticker", "market", "stage", "provider", "model", "status", "error_msg", "run_id"):
        if str_col not in df.columns:
            df[str_col] = ""
        df[str_col] = df[str_col].fillna("").astype(str)

    if "metadata" not in df.columns:
        df["metadata"] = [{} for _ in range(len(df))]

    ts = pd.to_datetime(df["created_at"], utc=True, errors="coerce")
    df["local_ts"] = ts.dt.tz_convert(ZoneInfo(tz_name))
    df["local_date"] = df["local_ts"].dt.strftime("%Y-%m-%d")
    return df


def compute_summary_metrics(df: pd.DataFrame, tz_name: str = "Asia/Kolkata") -> dict[str, Any]:
    """Computes top-line KPIs and agent/RAG efficiency indicators from prepared logs."""
    if df.empty:
        return {
            "today_calls": 0,
            "today_tokens": 0,
            "fallback_rate": 0.0,
            "avg_latency_ms": 0.0,
            "cache_hits": 0,
            "runs_logged": 0,
            "loop_rate": 0.0,
            "avg_rag_chunks": None,
            "avg_web_sources": None,
            "error_rate": 0.0,
        }

    today_str = datetime.now(ZoneInfo(tz_name)).strftime("%Y-%m-%d")
    api_df = df[df["stage"] != "cache_hit"]
    cache_df = df[df["stage"] == "cache_hit"]
    today_api = api_df[api_df["local_date"] == today_str]

    llm_df = api_df[~api_df["stage"].str.startswith("embedding_")]
    ok_llm_df = llm_df[llm_df["status"] == "success"]
    ok_api_df = api_df[api_df["status"] == "success"]

    fallback_rate = (float(llm_df["is_fallback"].mean()) * 100.0) if not llm_df.empty else 0.0
    error_rate = (float((api_df["status"] != "success").mean()) * 100.0) if not api_df.empty else 0.0
    avg_latency = float(ok_llm_df["latency_ms"].mean()) if not ok_llm_df.empty else (
        float(ok_api_df["latency_ms"].mean()) if not ok_api_df.empty else 0.0
    )

    run_rows = api_df[api_df["run_id"] != ""]
    if not run_rows.empty:
        run_max_iter = run_rows.groupby("run_id")["iteration"].max()
        runs_logged = int(len(run_max_iter))
        loop_rate = float((run_max_iter >= 1).mean()) * 100.0
    else:
        runs_logged = 0
        loop_rate = 0.0

    synth_rows = api_df[(api_df["stage"] == "critic_synthesis") & (api_df["status"] == "success")]
    rag_vals, web_vals = [], []
    for meta in synth_rows["metadata"]:
        if isinstance(meta, dict):
            if isinstance(meta.get("rag_chunks"), (int, float)):
                rag_vals.append(float(meta["rag_chunks"]))
            if isinstance(meta.get("web_sources"), (int, float)):
                web_vals.append(float(meta["web_sources"]))

    return {
        "today_calls": int(len(today_api)),
        "today_tokens": int(today_api["total_tokens"].sum()),
        "fallback_rate": fallback_rate,
        "avg_latency_ms": avg_latency,
        "cache_hits": int(len(cache_df)),
        "runs_logged": runs_logged,
        "loop_rate": loop_rate,
        "avg_rag_chunks": (sum(rag_vals) / len(rag_vals)) if rag_vals else None,
        "avg_web_sources": (sum(web_vals) / len(web_vals)) if web_vals else None,
        "error_rate": error_rate,
    }


def _fetch_logs(sb: Client, days: int | None) -> list[dict[str, Any]]:
    query = sb.table("llm_usage_logs").select("*").order("created_at", desc=True).limit(1000)
    if days is not None:
        since_iso = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
        query = query.gte("created_at", since_iso)
    res = query.execute()
    return res.data or []


def _fetch_rag_inventory(sb: Client) -> dict[str, Any]:
    out: dict[str, Any] = {
        "filings_count": None,
        "chunks_count": None,
        "unique_tickers": None,
        "filings_rows": [],
    }
    try:
        f_res = sb.table("filings_metadata").select(
            "ticker,market,filing_type,filing_date,chunk_count,created_at",
            count="exact",
        ).order("created_at", desc=True).limit(200).execute()
        rows = f_res.data or []
        out["filings_rows"] = rows
        out["filings_count"] = f_res.count if f_res.count is not None else len(rows)
        out["unique_tickers"] = len({r.get("ticker") for r in rows if r.get("ticker")})
    except Exception:
        pass

    try:
        c_res = sb.table("filing_chunks").select("id", count="exact").limit(1).execute()
        out["chunks_count"] = c_res.count
    except Exception:
        pass
    return out


def _render_password_gate(expected_password: str | None) -> bool:
    st.markdown("<h2 style='text-align: center;'>🔐 Admin Console</h2>", unsafe_allow_html=True)
    if not expected_password:
        st.error(
            "`ADMIN_PASSWORD` is not configured. Add it to Streamlit Cloud → App Settings → Secrets "
            "(or your local environment) to enable `?view=admin`."
        )
        if st.button("← Back to App"):
            st.query_params.clear()
            st.rerun()
        return False

    if st.session_state.get("is_admin"):
        return True

    _, mid, _ = st.columns([1, 1.4, 1])
    with mid:
        with st.container(border=True):
            with st.form("admin_login_form", clear_on_submit=True):
                entered = st.text_input("Admin password", type="password")
                submitted = st.form_submit_button("Sign in")
                if submitted:
                    if hmac.compare_digest(entered.encode("utf-8"), expected_password.encode("utf-8")):
                        st.session_state["is_admin"] = True
                        st.rerun()
                    else:
                        st.error("Incorrect password.")
            if st.button("← Back to App"):
                st.query_params.clear()
                st.rerun()
    return False


def render_admin_dashboard(
    admin_password: str | None,
    supabase_url: str | None,
    supabase_key: str | None,
) -> None:
    """Entry point called from `app_streamlit.py` when `?view=admin` is present."""
    if not _render_password_gate(admin_password):
        return

    # Top toolbar
    head_l, head_r1, head_r2, head_r3, head_r4 = st.columns([4.2, 1.2, 1.2, 1.3, 1.0])
    with head_l:
        st.markdown("## 🛠️ LLM & RAG Observability")
    with head_r1:
        if st.button("← App", use_container_width=True):
            st.query_params.clear()
            st.rerun()
    with head_r2:
        if st.button("🔄 Refresh", use_container_width=True):
            st.rerun()
    with head_r3:
        if st.button("🧹 Clear Cache", use_container_width=True, help="Clears Streamlit's 6h valuation/AI cache."):
            st.cache_data.clear()
            st.toast("Streamlit cache cleared.", icon="✅")
    with head_r4:
        if st.button("Log out", use_container_width=True):
            st.session_state["is_admin"] = False
            st.rerun()

    sb = _get_sb_client(supabase_url, supabase_key)
    if sb is None:
        st.error(
            "`SUPABASE_URL` or `SUPABASE_KEY` is missing. Configure both in Streamlit Secrets "
            "to load telemetry and RAG inventory."
        )
        return

    # Controls row
    ctrl1, ctrl2 = st.columns([2, 1])
    with ctrl1:
        window_label = st.radio(
            "Time window",
            ["Last 7 days", "Last 14 days", "Last 30 days", "All (latest 1,000)"],
            index=1,
            horizontal=True,
        )
    with ctrl2:
        tz_choice = st.radio("Timezone", ["IST", "UTC"], index=0, horizontal=True)

    tz_name = "Asia/Kolkata" if tz_choice == "IST" else "UTC"
    days_map = {"Last 7 days": 7, "Last 14 days": 14, "Last 30 days": 30, "All (latest 1,000)": None}
    days = days_map[window_label]

    try:
        raw_rows = _fetch_logs(sb, days)
    except Exception as exc:
        st.error(
            f"Could not query `public.llm_usage_logs`: {type(exc).__name__}: {str(exc)[:250]}\n\n"
            "If you haven't created the telemetry table yet, run `supabase_admin_migration.sql` "
            "in Supabase → SQL Editor."
        )
        return

    inv = _fetch_rag_inventory(sb)
    df = prepare_logs_dataframe(raw_rows, tz_name=tz_name)
    stats = compute_summary_metrics(df, tz_name=tz_name)

    # Top KPI strip
    st.markdown("#### Today & Storage Overview")
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Today's API Calls", f"{stats['today_calls']:,}")
    k2.metric("Today's Tokens", f"{stats['today_tokens']:,}")
    k3.metric("Fallback Rate", f"{stats['fallback_rate']:.1f}%")
    k4.metric("Avg LLM Latency", f"{stats['avg_latency_ms']:,.0f} ms")
    k5.metric("Cache Hits", f"{stats['cache_hits']:,}", help="Button-click runs served at 0 tokens from st.cache_data.")
    filings_txt = f"{inv['filings_count']:,}" if inv["filings_count"] is not None else "n/a"
    chunks_delta = f"{inv['chunks_count']:,} chunks" if inv["chunks_count"] is not None else None
    k6.metric("Indexed Filings", filings_txt, delta=chunks_delta)

    # Second KPI strip: Agent & RAG efficiency
    e1, e2, e3, e4, e5 = st.columns(5)
    e1.metric("Agent Runs", f"{stats['runs_logged']:,}")
    e2.metric("Critic Loop Rate", f"{stats['loop_rate']:.1f}%", help="% of runs triggering the Iteration 1 follow-up pass.")
    e3.metric("Avg Filing Chunks/Run", f"{stats['avg_rag_chunks']:.1f}" if stats["avg_rag_chunks"] is not None else "n/a")
    e4.metric("Avg Web Sources/Run", f"{stats['avg_web_sources']:.1f}" if stats["avg_web_sources"] is not None else "n/a")
    e5.metric("429 / Error Rate", f"{stats['error_rate']:.1f}%")

    st.caption(
        f"Timestamps shown in {tz_choice} · Embedding token counts (`embedding_*`) are estimated "
        "at ~4 chars/token because the Python `google-genai` SDK omits `usageMetadata` on `embed_content`."
    )

    api_df = df[df["stage"] != "cache_hit"] if not df.empty else df

    # Charts
    if not api_df.empty:
        st.markdown("---")
        c1, c2 = st.columns(2)
        with c1:
            daily_tok = api_df.groupby(["local_date", "provider"], as_index=False)["total_tokens"].sum()
            fig_tok = px.bar(
                daily_tok,
                x="local_date",
                y="total_tokens",
                color="provider",
                title=f"Daily Tokens by Provider ({tz_choice})",
                labels={"local_date": "Date", "total_tokens": "Tokens", "provider": "Provider"},
                template="plotly_dark",
            )
            fig_tok.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(15, 23, 42, 0.45)",
                margin=dict(l=20, r=20, t=45, b=25),
            )
            st.plotly_chart(fig_tok, use_container_width=True)

        with c2:
            daily_calls = api_df.groupby(["local_date", "status"], as_index=False).size()
            daily_calls.rename(columns={"size": "calls"}, inplace=True)
            fig_calls = px.bar(
                daily_calls,
                x="local_date",
                y="calls",
                color="status",
                title=f"Daily API Calls by Status ({tz_choice})",
                labels={"local_date": "Date", "calls": "API Calls", "status": "Status"},
                color_discrete_map={"success": "#4ade80", "quota_429": "#fbbf24", "error": "#f87171"},
                template="plotly_dark",
            )
            fig_calls.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(15, 23, 42, 0.45)",
                margin=dict(l=20, r=20, t=45, b=25),
            )
            st.plotly_chart(fig_calls, use_container_width=True)

        c3, c4 = st.columns(2)
        with c3:
            stage_tok = api_df.groupby("stage", as_index=False)["total_tokens"].sum().sort_values(
                "total_tokens", ascending=True
            )
            fig_stage = px.bar(
                stage_tok,
                x="total_tokens",
                y="stage",
                orientation="h",
                title="Token Share by Agent Stage",
                labels={"total_tokens": "Tokens", "stage": "Stage"},
                template="plotly_dark",
            )
            fig_stage.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(15, 23, 42, 0.45)",
                margin=dict(l=20, r=20, t=45, b=25),
            )
            st.plotly_chart(fig_stage, use_container_width=True)

        with c4:
            model_calls = api_df.groupby(["model", "status"], as_index=False).size()
            model_calls.rename(columns={"size": "calls"}, inplace=True)
            fig_model = px.bar(
                model_calls,
                x="model",
                y="calls",
                color="status",
                title="Calls by Model",
                labels={"model": "Model", "calls": "API Calls", "status": "Status"},
                color_discrete_map={"success": "#38bdf8", "quota_429": "#fbbf24", "error": "#f87171"},
                template="plotly_dark",
            )
            fig_model.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(15, 23, 42, 0.45)",
                margin=dict(l=20, r=20, t=45, b=25),
            )
            st.plotly_chart(fig_model, use_container_width=True)
    else:
        st.info("No LLM/embedding calls logged in the selected window yet. Run a valuation on the main app to populate logs.")

    # Filterable call log table
    st.markdown("---")
    st.markdown("#### Recent Calls & Errors")
    if not df.empty:
        f1, f2, f3, f4 = st.columns(4)
        with f1:
            mkt_filter = st.selectbox("Market", ["All", "US", "IN"])
        with f2:
            status_opts = ["All"] + sorted(df["status"].unique().tolist())
            status_filter = st.selectbox("Status", status_opts)
        with f3:
            stage_opts = ["All"] + sorted(df["stage"].unique().tolist())
            stage_filter = st.selectbox("Stage", stage_opts)
        with f4:
            ticker_search = st.text_input("Ticker filter", "").strip().upper()

        filt = df.copy()
        if mkt_filter != "All":
            filt = filt[filt["market"] == mkt_filter]
        if status_filter != "All":
            filt = filt[filt["status"] == status_filter]
        if stage_filter != "All":
            filt = filt[filt["stage"] == stage_filter]
        if ticker_search:
            filt = filt[filt["ticker"].str.contains(ticker_search, na=False)]

        display = pd.DataFrame(
            {
                f"Time ({tz_choice})": filt["local_ts"].dt.strftime("%Y-%m-%d %H:%M:%S"),
                "Ticker": filt["ticker"],
                "Market": filt["market"],
                "Stage": filt["stage"],
                "Provider": filt["provider"],
                "Model": filt["model"],
                "Fallback": filt["is_fallback"],
                "Iter": filt["iteration"],
                "In Tok": filt["input_tokens"],
                "Out Tok": filt["output_tokens"],
                "Reason Tok": filt["reasoning_tokens"],
                "Total Tok": filt["total_tokens"],
                "Est?": filt["tokens_estimated"],
                "Latency (ms)": filt["latency_ms"],
                "Status": filt["status"],
                "Error": filt["error_msg"],
            }
        )
        st.dataframe(display, use_container_width=True, hide_index=True)

        csv_bytes = display.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download Filtered Logs (CSV)",
            data=csv_bytes,
            file_name=f"llm_usage_logs_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv",
        )
    else:
        st.caption("No rows to display.")

    # Indexed filings inventory
    with st.expander(f"📚 Indexed Filings in Supabase ({inv['filings_count'] or 0} filings across {inv['unique_tickers'] or 0} tickers)"):
        if inv["filings_rows"]:
            f_df = pd.DataFrame(inv["filings_rows"])
            st.dataframe(f_df, use_container_width=True, hide_index=True)
        else:
            st.caption("No filings indexed in `public.filings_metadata` yet.")
