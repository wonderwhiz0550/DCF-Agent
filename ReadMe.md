# 📊 Expectation Investing — DCF Valuation & Agentic RAG Research Tool

A full-stack, **$0/month** equity valuation and AI research application built with **Streamlit**, **LangGraph**, **Supabase (`pgvector`)**, **Gemini**, and **Groq**.

It combines a deterministic, multi-stage **Free-Cash-Flow-to-Equity (FCFE) DCF & Correlated Monte Carlo** valuation engine (supporting **US** and **India** markets) with a **3-stage Agentic AI research workflow** (`Planner → Researcher → Critic`) grounded in regulatory filings (SEC EDGAR 10-K/10-Q & PDF annual reports), live web/news search, and exact DCF scenario modeling.

Designed to run smoothly on **8 GB RAM laptops** and within **Streamlit Community Cloud's free 1 GB RAM limit** (zero PyTorch, zero local LLM overhead).

---

## ✨ Key Features

### 1. Quantitative Valuation Engine (`ExpectationInvesting_Code.py`)
* **Dual-Market Presets:** Built-in defaults for **United States** (`$`, S&P 500 beta, US 10Y Treasury) and **India** (`₹`, Nifty 50 beta, India 10Y G-Sec, automatic `.NS` suffix handling).
* **Multi-Stage FCFE DCF:** Models a high-growth phase followed by a linear transition to terminal growth, with optional **FCF margin mean-reversion**.
* **Correlated Monte Carlo Simulation:** Runs up to 20,000 correlated simulations across revenue growth, cost of equity (CAPM), terminal growth, FCF margin, and exit multiple.
* **Reverse DCF (Expectations Investing):** Solves for the **market-implied revenue growth rate** baked into the current stock price and compares it against your model.
* **Owner-Earnings Adjustments:** Optional deduction of **Stock-Based Compensation (SBC)** from FCF and addition of **excess net cash** per share.

### 2. Filing RAG Store (`rag_store.py` + `supabase_schema.sql`)
* **Zero-PyTorch Embeddings:** Uses Google's free **`gemini-embedding-001`** API (`768` dimensions, L2-normalized) stored in **Supabase (`pgvector`)**.
* **Auto-Ingestion (US):** Automatically fetches, chunks, and indexes the latest **10-K** (Item 1, Item 1A, Item 7) and **10-Q** from SEC EDGAR via `edgartools`.
* **PDF Support (India / Custom):** Includes `ingest_pdf_report()` using `pypdf` for indexing Indian annual reports and BSE/NSE filings.
* **Deduplication & Token Savings:** Tracks ingested filings in `public.filings_metadata` so each filing is embedded only once until a newer filing date is published.

### 3. Three-Stage Agentic Research & Tools (`agentic_research.py` + `tools.py`)
* **Planner Node:** Reads the DCF output, warnings, and implied growth gap to generate targeted filing (`rag_queries`) and live news/macro (`web_queries`) search plans.
* **Researcher Node:** Executes vector retrieval from Supabase, runs free live web/news searches via `ddgs`, and computes exact deterministic **Bear / Base / Bull** price targets and stress-test shocks using `run_dcf_sensitivity()`.
* **Critic & Synthesizer Node:** Verifies evidence coverage (looping back once if gaps exist) and synthesizes a concise, 500-word, 7-section investment brief with inline citations and source links.
* **Resilient Free LLM Stack:** Uses **`gemini-3.5-flash-lite`** as primary with automatic fallback to **Groq (`openai/gpt-oss-120b`)**.

---

## 🏗️ Architecture

```mermaid
flowchart TD
    subgraph UI ["Streamlit UI (app_streamlit.py)"]
        A[Inputs: Market, Ticker, DCF Sliders] --> B[Run Valuation]
        B --> C[KPIs, Plotly Histogram & 7-Section Brief]
    end

    subgraph Core ["Deterministic Valuation Core (ExpectationInvesting_Code.py)"]
        D[yfinance Data + CAPM + Correlated Monte Carlo + Reverse DCF]
    end

    subgraph Agent ["3-Stage Agentic Workflow (LangGraph — agentic_research.py)"]
        E[1. Planner Node<br/>Plans filing & web queries]
        F[2. Researcher Node<br/>Queries RAG, Web/News & DCF Tool]
        G[3. Critic & Synthesizer Node<br/>Checks gaps & writes 500-word brief]
        E --> F --> G
        G -. "Thin evidence? 1 retry" .-> F
    end

    subgraph Data ["Zero-Cost Data, RAG & Tools"]
        R[(Supabase pgvector<br/>gemini-embedding-001)]
        S[SEC EDGAR / PDFs<br/>edgartools & pypdf]
        W[Live Web & News<br/>ddgs]
        V[DCF Sensitivity Tool<br/>Exact Bear / Base / Bull]
        S --> R
    end

    subgraph LLM ["Free LLM Layer"]
        L1[Primary: Gemini 3.5 Flash-Lite]
        L2[Fallback: Groq openai/gpt-oss-120b]
    end

    B --> D
    D -- "DCF Context & Warnings" --> E
    F <--> R & W & V
    E & F & G <--> LLM
    G -- "Grounded Brief + Citations" --> C
```

---

## 📁 Repository Structure

```text
├── app_streamlit.py             # Streamlit front-end UI, Plotly charts, and 6-hour caching
├── ExpectationInvesting_Code.py # Pure-Python FCFE DCF, Monte Carlo, and Reverse DCF engine
├── agentic_research.py          # LangGraph Planner -> Researcher -> Critic workflow
├── rag_store.py                 # SEC EDGAR / PDF chunking, Gemini embeddings & Supabase pgvector
├── tools.py                     # Free web/news search (ddgs) & DCF sensitivity tool
├── supabase_schema.sql          # One-time SQL setup for pgvector tables & match RPC
├── requirements.txt             # Lean dependencies (< 300 MB RAM footprint)
└── secrets.toml.example         # Template for Streamlit Secrets
```

---

## 💻 Zero-Cost Tech Stack

| Layer | Technology | Cost |
| :--- | :--- | :---: |
| **Frontend & Hosting** | Streamlit Community Cloud | $0 |
| **Market Data** | `yfinance` | $0 |
| **Primary / Fallback LLM** | Google AI Studio (`gemini-2.5-flash-lite`) + Groq (`openai/gpt-oss-120b`) | $0 |
| **Embeddings** | Google AI Studio (`gemini-embedding-001`, 768-dim) | $0 |
| **Vector & Relational DB** | Supabase Free Tier (`pgvector`) | $0 |
| **Regulatory Filings** | SEC EDGAR API (`edgartools`) + `pypdf` | $0 |
| **Web & News Search** | `ddgs` | $0 |

---

## 🚀 Setup & Deployment

### Step 1: Configure Supabase (One-Time)
1. Create a free project at [supabase.com](https://supabase.com).
2. Open **SQL Editor → New Query**, paste the contents of `supabase_schema.sql`, and click **Run**.
3. Copy your **Project URL** and **`service_role` API key** from **Project Settings → API**.
   *(If you use the `anon` key instead, disable Row Level Security on `filings_metadata` and `filing_chunks`.)*

### Step 2: Configure Secrets
Create `.streamlit/secrets.toml` locally (or add these under **App Settings → Secrets** on Streamlit Community Cloud):

```toml
GOOGLE_API_KEY = "your-gemini-ai-studio-key"
GROQ_API_KEY = "your-groq-free-key"
SUPABASE_URL = "https://your-project-id.supabase.co"
SUPABASE_KEY = "your-supabase-service-role-key"
SEC_EDGAR_USER_AGENT = "YourName your.email@example.com"
# Optional: override Groq model without editing code
# GROQ_MODEL = "openai/gpt-oss-120b"
```

> **Note on `SEC_EDGAR_USER_AGENT`:** No registration or API key is required. SEC EDGAR only requires a custom `Name email@domain.com` string in the request header under its Fair Access policy.

### Step 3: Run Locally
```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
pip install -r requirements.txt
streamlit run app_streamlit.py
```

### Step 4: Deploy on Streamlit Community Cloud
1. Push all files to your GitHub repository (never commit `.streamlit/secrets.toml`).
2. Go to [share.streamlit.io](https://share.streamlit.io), connect your GitHub repo, and set the main file path to `app_streamlit.py`.
3. Paste your secrets into **App Settings → Secrets** and click **Deploy**.

---

## ⚠️ Disclaimer

This tool is for **educational and informational purposes only** and does not constitute financial or investment advice. Always verify quantitative assumptions and AI-generated citations against official company filings before making investment decisions.
