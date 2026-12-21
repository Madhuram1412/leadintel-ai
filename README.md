# LeadIntel AI — Autonomous Company Intelligence & Lead Enrichment Agent

LeadIntel AI is an end-to-end autonomous AI agent that visits company websites using **Playwright** browser automation, discovers high-signal business pages, cleans HTML into token-optimized Markdown with **BeautifulSoup**, extracts verified company intelligence via the **OpenAI API** (with a strict zero-fabrication grounded extractive fallback when no API key is configured), validates outputs with **Pydantic v2**, persists history in **SQLite**, exposes a **FastAPI** backend, and visualizes insights inside a dark-navy glassmorphism **Streamlit** SaaS dashboard.

---

## Key Capabilities

1. **Autonomous Web Scraping (`agent/crawler.py`)**
   - Accepts multiple company domains or URLs (`postman.com`, `supabase.com`, `vapi.ai`, or custom domains).
   - Uses **Playwright** (auto-detects bundled Chromium, Google Chrome, or Microsoft Edge) with `httpx` fallback.
   - Automatically discovers `About`, `Team`, `Leadership`, `Contact`, `Company`, `Pricing`, and `Products` pages.
   - Deduplicates normalized URLs, aborts heavy images/fonts/media during JS rendering, respects `robots.txt`, detects bot-blocking/CAPTCHAs cleanly without bypassing protections, and isolates per-domain failures.

2. **Intelligent Content Processing (`agent/cleaner.py`)**
   - Pre-extracts JSON-LD (`application/ld+json`), meta tags, `mailto:` / visible public emails, and LinkedIn URLs *before* stripping navigation/footer chrome.
   - Removes `<script>`, `<style>`, `<svg>`, cookie banners, hidden elements, and repeated boilerplate.
   - Converts clean HTML into concise Markdown optimized for LLM token budgets while preserving exact source URLs.

3. **Structured AI Extraction & Zero-Fabrication Guard (`agent/extractor.py`, `agent/schemas.py`)**
   - Extracts company name, industry, overview, products & services, target audience, Ideal Customer Profile (ICP), public business emails, leadership members & titles, LinkedIn URLs, data gaps, and confidence score (`0.0–1.0`).
   - Supports multiple LLM providers (`auto`, `openai`, `groq`, `gemini`, `anthropic`, `ollama`) with Pydantic v2 structured outputs and retry/exponential backoff.
   - **Post-extraction grounding verification** drops any email, LinkedIn URL, or leadership name not literally present in the crawled pages.
   - **Grounded Extractive Fallback**: if no LLM provider key is configured, runs strictly factual extractive parsing labeled `extractive_fallback` (never fabricates details).
   - **Optional Search Enrichment (`agent/search.py`)**: uses Tavily (`TAVILY_API_KEY`) or SerpAPI (`SERPAPI_API_KEY`) to look up external LinkedIn profile URLs for founders/leaders when not listed directly on the company website.

4. **12-Step Agentic Workflow (`agent/workflow.py`)**
   1. Accept company domains
   2. Validate inputs & enforce strict SSRF protection
   3. Launch browser automation
   4. Discover relevant pages
   5. Crawl and extract HTML content
   6. Clean & optimize website content into Markdown
   7. Send optimized context to the LLM (or grounded fallback)
   8. Extract structured company intelligence
   9. Validate outputs using Pydantic v2
   10. Calculate explainable confidence scores (`agent/scorer.py`)
   11. Track token usage and estimated API costs (`agent/pricing.py`)
   12. Persist to SQLite and export `outputs/output.json` & `outputs/output.csv`

5. **Professional SaaS Dashboard (`app.py`)**
   - Dark-navy gradient canvas, purple/blue accents, glassmorphism cards, Plotly charts, and 9 sections:
     - **Overview**
     - **Company Discovery** (live SSRF & domain validator + crawled page inventory)
     - **Run AI Agent** (live progress & step log console)
     - **Company Intelligence** (profile viewer, confidence gauge & breakdown, data gaps, source URLs)
     - **Leadership & Contacts**
     - **Extraction History** (SQLite run audit trail)
     - **Token & Cost Analytics**
     - **Export Reports** (`output.json` & `output.csv` downloads)
     - **Settings** (masked secret status & security posture)

6. **Security Controls (`utils/validators.py`, `utils/config.py`)**
   - API keys stored strictly in environment variables (`.env`), masked in API/UI responses, never exposed in frontend code.
   - Strict SSRF guard blocks `localhost`, loopback (`127.0.0.1`, `::1`), RFC1918 private IPs, link-local/metadata endpoints, decimal/hex IP tricks, non-HTTP schemes, URL credentials, non-standard ports, and private DNS resolutions.
   - Enforces per-domain crawl limits, request timeouts, polite delays, and `robots.txt` policies.

---

## Project Architecture

```text
LeadIntel AI/
├── agent/
│   ├── crawler.py          # Autonomous Playwright/httpx crawler & bot-block detector
│   ├── cleaner.py          # BeautifulSoup HTML cleaner, Markdown converter & token optimizer
│   ├── extractor.py        # Multi-provider LLM extractor (OpenAI/Groq/Gemini/Anthropic/Ollama) + fallback
│   ├── search.py           # Optional Tavily / SerpAPI founder LinkedIn URL enrichment
│   ├── schemas.py          # Pydantic v2 data schemas
│   ├── scorer.py           # Deterministic 0.0–1.0 confidence scoring
│   ├── pricing.py          # OpenAI token counting & cost estimation
│   └── workflow.py         # 12-step agentic workflow orchestrator
├── backend/
│   ├── api.py              # FastAPI REST API
│   └── database.py         # SQLite persistence layer
├── utils/
│   ├── config.py           # Environment configuration loader
│   ├── exporters.py        # JSON & CSV report exporters
│   ├── logger.py           # Structured logger
│   ├── robots.py           # robots.txt etiquette checker
│   └── validators.py       # Domain validation & SSRF protection
├── outputs/
│   ├── output.json         # Latest real extracted JSON report
│   └── output.csv          # Latest real extracted CSV report
├── tests/                  # Pytest unit & API test suite
├── app.py                  # Streamlit dashboard
├── main.py                 # CLI runner & FastAPI launcher
├── requirements.txt
├── .env.example
└── .gitignore
```

---

## Installation & Setup

### 1. Create a Python 3.11+ Virtual Environment

```bash
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Install Playwright Chromium (Optional if Chrome/Edge is already installed)

```bash
playwright install chromium
```

> LeadIntel AI automatically detects bundled Chromium first, then system Google Chrome or Microsoft Edge, and falls back to `httpx` if browser launch is unavailable.

### 4. Configure Environment Variables

```bash
cp .env.example .env
```

Edit `.env` and add your preferred LLM key (optional — without it, LeadIntel AI runs in honest `extractive_fallback` mode):

```env
LLM_PROVIDER=auto
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4o-mini

# Or use Groq / Gemini / Anthropic / Ollama:
# GROQ_API_KEY=...
# GEMINI_API_KEY=...
# ANTHROPIC_API_KEY=...
# OLLAMA_BASE_URL=http://localhost:11434/v1

# Optional bonus: enrich missing founder LinkedIn URLs
# TAVILY_API_KEY=...
# SERPAPI_API_KEY=...
```

---

## Running the Application

### Option A — Launch the Streamlit Dashboard (Recommended)

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

### Option B — Run the Autonomous Agent via CLI

```bash
# Default test domains: postman.com, supabase.com, vapi.ai
python main.py

# Custom domains and page limit
python main.py --domains postman.com supabase.com vapi.ai --max-pages 5

# Disable Playwright (httpx only) or skip LLM
python main.py --domains supabase.com --no-playwright --no-llm
```

Results are automatically saved to `outputs/output.json`, `outputs/output.csv`, and `outputs/leadintel.db`.

### Option C — Start the FastAPI Backend Server

```bash
python main.py --serve-api
```

Interactive OpenAPI docs: `http://127.0.0.1:8000/docs`

Key endpoints:
- `GET  /api/health` — service status
- `GET  /api/settings` — safe masked configuration
- `POST /api/validate` — validate & SSRF-check domains
- `POST /api/extract` — execute autonomous 12-step run
- `GET  /api/runs` — extraction run history
- `GET  /api/companies` — latest extracted company profiles
- `GET  /api/leadership` — verified leadership directory
- `GET  /api/analytics` — token & cost analytics
- `GET  /api/export/json` / `GET /api/export/csv` — downloadable reports

---

## Running Unit Tests

```bash
pytest -v
```

---

## Initial Test Domains

LeadIntel AI ships with real extraction outputs generated from:
1. `postman.com`
2. `supabase.com`
3. `vapi.ai`

Every unavailable field (such as unpublicized emails or leadership names) is explicitly left empty / marked in `data_gaps` rather than fabricated.
