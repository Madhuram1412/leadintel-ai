# SoftwareBrio — AI Engineer Intern Submission Kit

Everything required by the take-home assignment PDF beyond the codebase itself. Replace the `[placeholders]` with your own details before sending.

---

## 1. Ready-to-Send Submission Email

**To:** `support@softwarebrio.com`  
**Subject:** `[AI Intern Submission] - [Your Full Name]`

```text
Hi SoftwareBrio Team,

Please find my practical take-home assignment submission for the AI Engineer Intern role below.

1. Eligibility Confirmation
I am a [3rd-year / 4th-year undergraduate student / fresh graduate] in [Your Degree & Branch, e.g., B.Tech Computer Science] with no prior full-time software engineering experience.

2. Mandatory Screening Question (50% Technical Project Coordination & QA)
Question: "Are you 100% comfortable spending roughly 50% of your time on technical project coordination—specifically testing code/deliverables submitted by other stakeholders, tracking deadlines/boards, and writing documentation alongside your AI engineering work? (Yes / No)"
Answer: Yes

3. Submission Deliverables
- GitHub Repository: [https://github.com/<your-username>/<repo-name>]
- Sample Output Files: Included in the repo at outputs/output.json and outputs/output.csv (generated from postman.com, supabase.com, and vapi.ai)
- Loom Walkthrough (2–3 min): [https://www.loom.com/share/<your-video-id>]
- LinkedIn Profile: [https://www.linkedin.com/in/<your-handle>]

4. Brief Technical Highlights
- Autonomous crawling with Playwright headless browser automation (+ httpx fallback) and automatic subpage discovery (/about, /company, /team, /pricing, /contact).
- HTML-to-Markdown token optimization (98%+ token reduction: e.g., postman.com 622k -> 3.3k tokens, supabase.com 360k -> 4.4k tokens, vapi.ai 275k -> 2.1k tokens).
- Strict Pydantic v2 structured outputs with multi-provider LLM support (OpenAI, Groq, Gemini, Anthropic, Ollama) plus a zero-fabrication grounded extractive fallback when no API key is configured.
- Bonus features implemented:
  • Per-domain token usage & estimated API cost tracking (agent/pricing.py).
  • Optional Tavily / SerpAPI search integration for enriching missing founder LinkedIn profile URLs (agent/search.py).
- Resilience: Graceful handling of 404s, timeouts, bot blockers, missing fields, and SSRF protection (validated with automated pytest suite).

Thank you for your time and review. I look forward to hearing from you.

Best regards,
[Your Full Name]
[Your Phone Number]
[Your LinkedIn URL]
```

---

## 2. Loom / Screen Recording Script (2–3 Minutes Max)

Record your screen at 1080p with audio. Keep it crisp and under 3 minutes.

- **0:00–0:25 — Intro & Repo Overview**
  - Show VS Code / GitHub repo folder tree (`agent/`, `backend/`, `utils/`, `outputs/`, `tests/`).
  - Say: *"Hi, I'm [Name]. This is LeadIntel AI, my autonomous lead enrichment agent built for the SoftwareBrio take-home assignment. It takes a list of domains, crawls key pages with Playwright, optimizes the HTML into clean Markdown, and extracts Pydantic-validated company intelligence with cost tracking."*

- **0:25–1:05 — Code Architecture Walkthrough**
  - Briefly open:
    1. `agent/crawler.py` — Playwright headless rendering, subpage discovery, `robots.txt` check, graceful 404/timeout/bot-block handling.
    2. `agent/cleaner.py` — Strips scripts/SVGs/CSS/boilerplate and compresses HTML into token-budgeted Markdown.
    3. `agent/extractor.py` & `agent/schemas.py` — Pydantic v2 structured output schema, multi-provider LLM support (OpenAI/Groq/Gemini/Anthropic/Ollama), grounding verification, and `extractive_fallback`.
    4. `agent/search.py` & `agent/pricing.py` — Optional Tavily/SerpAPI LinkedIn lookup and per-domain token/cost tracking.

- **1:05–1:55 — Live Terminal Run**
  - Run tests quickly: `pytest -q` (shows all tests passing in ~4 seconds).
  - Run the pipeline: `python main.py --domains postman.com supabase.com vapi.ai`
  - Highlight the logs showing Playwright crawling, 404s on `vapi.ai/about` being skipped cleanly without crashing, and token compression metrics.

- **1:55–2:35 — Extracted Output Walkthrough**
  - Open `outputs/output.json` (and optionally `outputs/output.csv`).
  - Point out:
    - Token savings (`raw_tokens_before_cleaning` vs `tokens_after_cleaning`: 622k → 3.3k for Postman, 360k → 4.4k for Supabase, 275k → 2.1k for Vapi).
    - Structured fields: `company_overview`, `ideal_customer_profile`, `public_emails`, `leadership`, `linkedin_urls`, `confidence_score`, `data_gaps`, and `source_references`.
    - Honest handling of missing fields (zero fabrication).

- **2:35–2:50 — Wrap-up**
  - Mention `README.md` setup instructions, `.env.example`, and optional Streamlit dashboard (`streamlit run app.py`).
  - Thank the reviewer and end the recording.

---

## 3. Final Pre-Submission Checklist

- [ ] Code pushed to a public GitHub repository (confirm `.env` is NOT committed; `.gitignore` ignores it).
- [ ] `requirements.txt` and `README.md` verified.
- [ ] `outputs/output.json` and `outputs/output.csv` contain results for `postman.com`, `supabase.com`, and `vapi.ai`.
- [ ] `pytest -q` passes cleanly.
- [ ] 2–3 minute Loom video recorded and link set to "Anyone with the link can view".
- [ ] Email sent to `support@softwarebrio.com` with subject `[AI Intern Submission] - [Your Full Name]`, explicit `Yes` answer to the 50% TPM/QA question, GitHub link, Loom link, and LinkedIn profile URL.
- [ ] Submitted within 48–72 hours of receiving the assignment PDF.
