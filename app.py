"""LeadIntel AI — Modern Dark-Navy Neon Glassmorphism SaaS Dashboard (Streamlit)."""

from __future__ import annotations

import html
from typing import Any, Dict, List

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from agent.pricing import MODEL_PRICING_PER_1M, estimate_cost_usd
from agent.schemas import CompanyIntelligence
from agent.workflow import LeadIntelWorkflow
from backend.database import Database
from utils.config import DEFAULT_TEST_DOMAINS, get_settings
from utils.exporters import (
    record_to_csv_row,
    records_to_csv_string,
    records_to_json_string,
)
from utils.validators import parse_domain_batch, validate_domain

# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="LeadIntel AI — Autonomous Company Intelligence",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="auto",
)

# ---------------------------------------------------------------------------
# Navigation Constants & Session State
# ---------------------------------------------------------------------------
NAV_ITEMS = [
    "Overview",
    "Company Discovery",
    "Run AI Agent",
    "Company Intelligence",
    "Leadership & Contacts",
    "Extraction History",
    "Token & Cost Analytics",
    "Export Reports",
    "Settings",
]

NAV_LABELS = {
    "Overview": "🏠  Overview",
    "Company Discovery": "🔍  Company Discovery",
    "Run AI Agent": "▶️  Run AI Agent",
    "Company Intelligence": "🗄️  Company Intelligence",
    "Leadership & Contacts": "👥  Leadership & Contacts",
    "Extraction History": "🕘  Extraction History",
    "Token & Cost Analytics": "📊  Token & Cost Analytics",
    "Export Reports": "📥  Export Reports",
    "Settings": "⚙️  Settings",
}

if "nav_page" not in st.session_state:
    st.session_state["nav_page"] = "Overview"
if "selected_domain" not in st.session_state:
    st.session_state["selected_domain"] = None
if "last_run_logs" not in st.session_state:
    st.session_state["last_run_logs"] = []
if "last_run_progress" not in st.session_state:
    st.session_state["last_run_progress"] = None  # None -> auto from DB

# ---------------------------------------------------------------------------
# Theme & Neon Glassmorphism CSS (Matching Reference Design)
# ---------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@600;700;800&family=JetBrains+Mono:wght@400;500&family=Caveat:wght@500;600&display=swap');

:root {
    --bg-deep: #060a18;
    --bg-card: rgba(13, 20, 42, 0.72);
    --bg-card-hover: rgba(19, 29, 58, 0.85);
    --border-soft: rgba(148, 163, 184, 0.14);
    --purple: #8b5cf6;
    --indigo: #6366f1;
    --blue: #3b82f6;
    --cyan: #38bdf8;
    --emerald: #10b981;
    --amber: #f59e0b;
    --rose: #f43f5e;
    --text-main: #f8fafc;
    --text-muted: #94a3b8;
}

/* Global canvas with subtle top-right & bottom aurora glow */
.stApp {
    background:
        radial-gradient(ellipse 65% 42% at 62% -5%, rgba(124, 58, 237, 0.28), transparent 62%),
        radial-gradient(ellipse 50% 35% at 88% 8%, rgba(56, 189, 248, 0.18), transparent 58%),
        radial-gradient(ellipse 45% 40% at 15% 18%, rgba(79, 70, 229, 0.16), transparent 60%),
        linear-gradient(165deg, #050814 0%, #070d20 50%, #050916 100%);
    color: var(--text-main);
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

/* Reduce top padding so hero sits cleanly like a native SaaS app */
.block-container {
    padding-top: 0.75rem !important;
    padding-bottom: 1.8rem !important;
    padding-left: 1.75rem !important;
    padding-right: 1.75rem !important;
    max-width: 100% !important;
}

header[data-testid="stHeader"] {
    background: transparent !important;
    height: 1.1rem !important;
}
[data-testid="stToolbar"], #MainMenu, footer { visibility: hidden; }

/* Sidebar */
section[data-testid="stSidebar"] {
    background:
        radial-gradient(circle at 20% 96%, rgba(99, 102, 241, 0.34), transparent 46%),
        radial-gradient(circle at 80% 98%, rgba(56, 189, 248, 0.22), transparent 42%),
        linear-gradient(180deg, #090e21 0%, #070b1a 100%) !important;
    border-right: 1px solid rgba(148, 163, 184, 0.12) !important;
}
section[data-testid="stSidebar"] > div {
    padding-top: 0.95rem !important;
}
section[data-testid="stSidebar"] .stButton {
    margin-bottom: -0.45rem !important;
}
section[data-testid="stSidebar"] .stButton > button {
    width: 100% !important;
    justify-content: flex-start !important;
    text-align: left !important;
    padding: 0.54rem 0.9rem !important;
    border-radius: 10px !important;
    font-size: 0.88rem !important;
    font-weight: 500 !important;
    color: #cbd5e1 !important;
    background: transparent !important;
    border: 1px solid transparent !important;
    box-shadow: none !important;
    transition: all 0.18s ease !important;
}
section[data-testid="stSidebar"] .stButton > button p {
    margin: 0 !important;
    text-align: left !important;
}
section[data-testid="stSidebar"] .stButton > button:hover {
    background: rgba(99, 102, 241, 0.16) !important;
    border-color: rgba(139, 92, 246, 0.32) !important;
    color: #ffffff !important;
    transform: none !important;
}
section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
    background: linear-gradient(90deg, rgba(124, 58, 237, 0.78) 0%, rgba(79, 70, 229, 0.48) 100%) !important;
    border: 1px solid rgba(167, 139, 250, 0.48) !important;
    color: #ffffff !important;
    font-weight: 600 !important;
    box-shadow: 0 6px 20px rgba(124, 58, 237, 0.30), inset 0 1px 0 rgba(255,255,255,0.12) !important;
}

/* Brand */
.sb-brand {
    padding: 0.15rem 0.25rem 0.9rem 0.25rem;
}
.sb-brand-name {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 1.42rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    margin: 0.35rem 0 0.12rem 0;
    line-height: 1.1;
}
.ai-grad {
    background: linear-gradient(90deg, #8b5cf6 0%, #38bdf8 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.sb-tagline {
    color: #94a3b8;
    font-size: 0.78rem;
    line-height: 1.35;
    margin: 0;
}

.sb-powered {
    margin-top: 1.1rem;
    padding: 0.95rem 0.9rem;
    border-radius: 14px;
    background: linear-gradient(145deg, rgba(88, 28, 135, 0.28) 0%, rgba(15, 23, 42, 0.72) 100%);
    border: 1px solid rgba(139, 92, 246, 0.32);
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
    display: flex;
    align-items: center;
    gap: 0.72rem;
}
.sb-powered-title {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 0.85rem;
    font-weight: 700;
    color: #f1f5f9;
    margin: 0;
    line-height: 1.25;
}
.sb-powered-sub {
    font-size: 0.71rem;
    color: #94a3b8;
    margin: 0.2rem 0 0 0;
    line-height: 1.3;
}

/* Top bar badges */
.topbar-right {
    display: flex;
    align-items: center;
    justify-content: flex-end;
    gap: 0.65rem;
    margin-bottom: 0.35rem;
}
.online-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.42rem;
    padding: 0.3rem 0.85rem;
    border-radius: 999px;
    background: rgba(16, 185, 129, 0.14);
    border: 1px solid rgba(16, 185, 129, 0.42);
    color: #6ee7b7;
    font-size: 0.78rem;
    font-weight: 600;
    box-shadow: 0 0 18px rgba(16, 185, 129, 0.18);
}
.online-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #10b981;
    box-shadow: 0 0 10px #10b981;
}
.avatar-circle {
    width: 34px;
    height: 34px;
    border-radius: 50%;
    background: linear-gradient(135deg, #a855f7 0%, #3b82f6 100%);
    color: #ffffff;
    font-size: 0.76rem;
    font-weight: 700;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    border: 1px solid rgba(255,255,255,0.22);
    box-shadow: 0 0 18px rgba(139, 92, 246, 0.4);
}

/* Animations */
@keyframes fadeUp {
    from { opacity: 0; transform: translateY(10px); }
    to { opacity: 1; transform: translateY(0); }
}
@keyframes orbPulse {
    0%, 100% { filter: drop-shadow(0 0 14px rgba(139, 92, 246, 0.55)); }
    50% { filter: drop-shadow(0 0 24px rgba(56, 189, 248, 0.72)); }
}

/* Hero Banner */
.hero-wrap {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 1.5rem;
    padding: 0.35rem 0.2rem 1.05rem 0.2rem;
    animation: fadeUp 0.4s ease-out;
}
.hero-left {
    display: flex;
    align-items: center;
    gap: 1.25rem;
}
.ai-orb {
    animation: orbPulse 4s ease-in-out infinite;
    flex-shrink: 0;
}
.hero-greet {
    font-size: 0.94rem;
    color: #e2e8f0;
    font-weight: 500;
    margin: 0 0 0.05rem 0;
}
.hero-brand {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 2.75rem;
    font-weight: 800;
    letter-spacing: -0.03em;
    line-height: 1.02;
    margin: 0;
    color: #ffffff;
}
.hero-role {
    font-size: 1rem;
    font-weight: 600;
    color: #e2e8f0;
    margin: 0.3rem 0 0.18rem 0;
}
.hero-desc {
    font-size: 0.82rem;
    color: #94a3b8;
    margin: 0;
    max-width: 520px;
}
.hero-right {
    text-align: right;
    flex-shrink: 0;
}
.hero-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    padding: 0.55rem 1.05rem;
    border-radius: 12px;
    background: rgba(15, 23, 42, 0.72);
    border: 1px solid rgba(148, 163, 184, 0.22);
    color: #e2e8f0;
    font-size: 0.78rem;
    font-weight: 500;
    box-shadow: 0 8px 24px rgba(0,0,0,0.3);
}
.hero-script {
    font-family: 'Caveat', cursive;
    font-size: 1.38rem;
    color: #cbd5e1;
    margin: 0.55rem 0.2rem 0 0;
    opacity: 0.92;
}

/* Sub-page compact hero */
.subhero {
    background: linear-gradient(135deg, rgba(124, 58, 237, 0.20) 0%, rgba(37, 99, 235, 0.14) 55%, rgba(13, 20, 42, 0.78) 100%);
    border: 1px solid rgba(139, 92, 246, 0.30);
    border-radius: 16px;
    padding: 1.25rem 1.55rem;
    margin-bottom: 1.15rem;
    backdrop-filter: blur(14px);
    animation: fadeUp 0.35s ease-out;
}
.subhero h1 {
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 1.65rem !important;
    font-weight: 800 !important;
    margin: 0 !important;
    background: linear-gradient(90deg, #ffffff, #c4b5fd, #7dd3fc);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.subhero p {
    color: #cbd5e1;
    font-size: 0.88rem;
    margin: 0.28rem 0 0 0;
}

/* 7-column glowing KPI strip */
.kpi-strip-card {
    position: relative;
    border-radius: 14px;
    padding: 0.9rem 0.85rem;
    background: var(--bg-card);
    border: 1px solid var(--border-soft);
    backdrop-filter: blur(14px);
    display: flex;
    align-items: center;
    gap: 0.7rem;
    min-height: 82px;
    overflow: hidden;
    transition: transform 0.2s ease, border-color 0.2s ease;
    animation: fadeUp 0.35s ease-out;
}
.kpi-strip-card:hover {
    transform: translateY(-2px);
}
.kpi-icon-box {
    width: 38px;
    height: 38px;
    border-radius: 10px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.15rem;
    flex-shrink: 0;
}
.kpi-num {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 1.38rem;
    font-weight: 800;
    color: #f8fafc;
    line-height: 1.05;
}
.kpi-lbl {
    font-size: 0.7rem;
    color: #cbd5e1;
    line-height: 1.2;
    margin-top: 0.16rem;
    font-weight: 500;
}

/* Color tints matching reference */
.tint-indigo { border-color: rgba(129, 140, 248, 0.34); background: linear-gradient(145deg, rgba(67, 56, 202, 0.20), rgba(11, 17, 36, 0.84)); }
.tint-emerald { border-color: rgba(16, 185, 129, 0.34); background: linear-gradient(145deg, rgba(6, 95, 70, 0.22), rgba(11, 17, 36, 0.84)); }
.tint-rose { border-color: rgba(244, 63, 94, 0.34); background: linear-gradient(145deg, rgba(136, 19, 55, 0.22), rgba(11, 17, 36, 0.84)); }
.tint-blue { border-color: rgba(56, 189, 248, 0.34); background: linear-gradient(145deg, rgba(7, 89, 133, 0.22), rgba(11, 17, 36, 0.84)); }
.tint-amber { border-color: rgba(245, 158, 11, 0.34); background: linear-gradient(145deg, rgba(120, 53, 15, 0.22), rgba(11, 17, 36, 0.84)); }
.tint-purple { border-color: rgba(168, 85, 247, 0.34); background: linear-gradient(145deg, rgba(88, 28, 135, 0.24), rgba(11, 17, 36, 0.84)); }
.tint-teal { border-color: rgba(20, 184, 166, 0.34); background: linear-gradient(145deg, rgba(17, 94, 89, 0.22), rgba(11, 17, 36, 0.84)); }

/* Panel / glass card */
.panel {
    background: var(--bg-card);
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 16px;
    padding: 1.05rem 1.15rem;
    backdrop-filter: blur(14px);
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.32);
    animation: fadeUp 0.4s ease-out;
}
.panel-title {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 1.02rem;
    font-weight: 700;
    color: #f8fafc;
    margin: 0;
    display: flex;
    align-items: center;
    gap: 0.45rem;
}
.panel-sub {
    font-size: 0.77rem;
    color: #94a3b8;
    margin: 0.15rem 0 0.7rem 0;
}

/* Native bordered containers styled as glass panels */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(13, 20, 42, 0.72) !important;
    border: 1px solid rgba(148, 163, 184, 0.16) !important;
    border-radius: 16px !important;
    padding: 0.9rem 1rem !important;
    backdrop-filter: blur(14px);
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.30);
}

/* Company Result Cards inside Overview */
.comp-card {
    background: linear-gradient(160deg, rgba(17, 26, 52, 0.86) 0%, rgba(10, 16, 34, 0.92) 100%);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 14px;
    padding: 0.95rem 1rem;
    min-height: 194px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    overflow: hidden;
    transition: transform 0.2s ease, border-color 0.2s ease;
    box-shadow: 0 6px 20px rgba(0, 0, 0, 0.26);
}
.comp-card:hover {
    transform: translateY(-2px);
    border-color: rgba(139, 92, 246, 0.48);
}
.comp-head {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 0.45rem;
    min-width: 0;
}
.comp-logo {
    width: 38px;
    height: 38px;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-weight: 800;
    font-size: 1rem;
    color: #fff;
    flex-shrink: 0;
}
.conf-pill {
    padding: 0.18rem 0.48rem;
    border-radius: 999px;
    font-size: 0.67rem;
    font-weight: 700;
    background: rgba(16, 185, 129, 0.18);
    border: 1px solid rgba(16, 185, 129, 0.45);
    color: #6ee7b7;
    white-space: nowrap;
    flex-shrink: 0;
}
.comp-overview {
    font-size: 0.8rem;
    color: #cbd5e1;
    line-height: 1.45;
    margin: 0.65rem 0;
    display: -webkit-box;
    -webkit-line-clamp: 3;
    -webkit-box-orient: vertical;
    overflow: hidden;
}
.comp-meta {
    display: flex;
    flex-direction: column;
    gap: 0.28rem;
    font-size: 0.74rem;
    color: #94a3b8;
    border-top: 1px solid rgba(148, 163, 184, 0.12);
    padding-top: 0.52rem;
}
.comp-meta span, .comp-meta a {
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.comp-meta a {
    color: #7dd3fc !important;
    text-decoration: none;
}

/* Badges & Chips */
.badge {
    display: inline-block;
    padding: 0.22rem 0.62rem;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 600;
    margin-right: 0.35rem;
}
.badge-success { background: rgba(16, 185, 129, 0.16); color: #6ee7b7; border: 1px solid rgba(16, 185, 129, 0.38); }
.badge-partial { background: rgba(245, 158, 11, 0.16); color: #fcd34d; border: 1px solid rgba(245, 158, 11, 0.38); }
.badge-blocked, .badge-failed { background: rgba(244, 63, 94, 0.16); color: #fda4af; border: 1px solid rgba(244, 63, 94, 0.38); }
.badge-llm { background: rgba(139, 92, 246, 0.22); color: #ddd6fe; border: 1px solid rgba(139, 92, 246, 0.45); }
.badge-fallback { background: rgba(56, 189, 248, 0.16); color: #bae6fd; border: 1px solid rgba(56, 189, 248, 0.38); }

.chip {
    display: inline-block;
    padding: 0.26rem 0.68rem;
    border-radius: 8px;
    font-size: 0.79rem;
    background: rgba(99, 102, 241, 0.16);
    border: 1px solid rgba(129, 140, 248, 0.30);
    color: #e2e8f0;
    margin: 0.18rem 0.26rem 0.18rem 0;
}
.chip-aud {
    background: rgba(56, 189, 248, 0.14);
    border: 1px solid rgba(56, 189, 248, 0.30);
    color: #e0f2fe;
}
.chip-gap {
    background: rgba(245, 158, 11, 0.12);
    border: 1px solid rgba(245, 158, 11, 0.30);
    color: #fde68a;
}

/* Status checklist rows */
.exec-row {
    display: flex;
    align-items: center;
    gap: 0.48rem;
    padding: 0.24rem 0;
    font-size: 0.76rem;
    color: #e2e8f0;
    white-space: nowrap;
}
.exec-check {
    width: 18px;
    height: 18px;
    border-radius: 50%;
    background: rgba(16, 185, 129, 0.2);
    border: 1px solid #10b981;
    color: #34d399;
    font-size: 0.68rem;
    font-weight: 800;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}
.exec-ring {
    width: 18px;
    height: 18px;
    border-radius: 50%;
    border: 2px solid rgba(99, 102, 241, 0.55);
    display: inline-flex;
    flex-shrink: 0;
}
.exec-ring-active {
    border-color: #38bdf8;
    box-shadow: 0 0 8px rgba(56, 189, 248, 0.65);
}

/* Buttons */
.stButton > button, .stDownloadButton > button {
    border-radius: 10px !important;
    font-weight: 600 !important;
    color: #f8fafc !important;
    transition: all 0.2s ease !important;
}
.stButton > button[kind="primary"] {
    background: linear-gradient(90deg, #8b5cf6 0%, #3b82f6 100%) !important;
    border: none !important;
    box-shadow: 0 6px 20px rgba(99, 102, 241, 0.42) !important;
}
.stButton > button[kind="primary"]:hover {
    transform: translateY(-1px);
    box-shadow: 0 8px 26px rgba(139, 92, 246, 0.55) !important;
}
div[data-testid="stDownloadButton"] > button[kind="primary"] {
    background: linear-gradient(90deg, #8b5cf6 0%, #6366f1 100%) !important;
    border: none !important;
    box-shadow: 0 4px 16px rgba(139, 92, 246, 0.35) !important;
}
div[data-testid="stDownloadButton"] > button[kind="secondary"] {
    background: linear-gradient(90deg, #2563eb 0%, #0ea5e9 100%) !important;
    border: none !important;
    color: #ffffff !important;
    box-shadow: 0 4px 16px rgba(56, 189, 248, 0.28) !important;
}

/* Clean View Details link-style button */
.stButton > button[kind="tertiary"],
.view-details-wrap .stButton > button {
    background: transparent !important;
    border: none !important;
    color: #a78bfa !important;
    padding: 0.2rem 0 !important;
    font-size: 0.8rem !important;
    box-shadow: none !important;
}

/* Inputs */
div[data-testid="stTextInput"] input,
div[data-testid="stTextArea"] textarea {
    background: rgba(9, 14, 30, 0.86) !important;
    border: 1px solid rgba(148, 163, 184, 0.22) !important;
    border-radius: 10px !important;
    color: #f1f5f9 !important;
}
div[data-testid="stTextInput"] input:focus,
div[data-testid="stTextArea"] textarea:focus {
    border-color: #8b5cf6 !important;
    box-shadow: 0 0 0 1px rgba(139, 92, 246, 0.45) !important;
}

/* Inline code */
code {
    background: rgba(30, 41, 59, 0.85) !important;
    color: #c4b5fd !important;
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 6px;
    padding: 0.08rem 0.36rem;
}
a { color: #7dd3fc !important; }
.soft-hr {
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(148, 163, 184, 0.22), transparent);
    margin: 0.85rem 0;
}
.section-kicker {
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #a78bfa;
    margin-bottom: 0.35rem;
}

/* =========================================================
   Responsive Mobile & Tablet Layouts (<= 960px / <= 640px)
   ========================================================= */
@media (max-width: 960px) {
    .block-container {
        padding-left: 1rem !important;
        padding-right: 1rem !important;
        padding-top: 2.2rem !important;
    }
    .hero-wrap {
        flex-direction: column;
        align-items: flex-start;
        gap: 0.85rem;
    }
    .hero-right {
        text-align: left;
    }
    .hero-brand {
        font-size: 2.1rem;
    }
    .ai-orb {
        width: 78px !important;
        height: 78px !important;
    }
}

@media (max-width: 640px) {
    /* Make the sidebar collapse/expand button clearly visible & tappable on mobile */
    header[data-testid="stHeader"] {
        height: 2.8rem !important;
        background: rgba(6, 10, 24, 0.75) !important;
        backdrop-filter: blur(8px);
    }
    [data-testid="stToolbar"] {
        visibility: visible !important;
    }
    .block-container {
        padding-left: 0.75rem !important;
        padding-right: 0.75rem !important;
        padding-top: 3.1rem !important;
        padding-bottom: 1.5rem !important;
    }
    .topbar-right {
        justify-content: flex-start;
        margin-bottom: 0.5rem;
    }
    .hero-left {
        flex-direction: column;
        align-items: flex-start;
        gap: 0.65rem;
    }
    .hero-brand {
        font-size: 1.9rem;
    }
    .hero-role {
        font-size: 0.92rem;
    }
    .hero-desc {
        font-size: 0.8rem;
    }
    .hero-pill {
        font-size: 0.7rem;
        padding: 0.42rem 0.75rem;
        flex-wrap: wrap;
    }
    .hero-script {
        font-size: 1.15rem;
        margin-top: 0.35rem;
    }
    /* Stack Streamlit columns cleanly on phones */
    div[data-testid="stHorizontalBlock"] {
        flex-wrap: wrap !important;
        gap: 0.55rem !important;
    }
    div[data-testid="stHorizontalBlock"] > div[data-testid="column"],
    div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {
        width: 100% !important;
        flex: 1 1 100% !important;
        min-width: 100% !important;
    }
    .kpi-strip-card {
        min-height: 68px;
        padding: 0.75rem 0.85rem;
    }
    .kpi-num {
        font-size: 1.25rem;
    }
    .exec-row {
        white-space: normal !important;
        font-size: 0.78rem;
    }
    .comp-card {
        min-height: auto;
    }
    .panel-sub {
        margin-bottom: 0.75rem !important;
        line-height: 1.4 !important;
    }
    div[data-testid="stDownloadButton"] {
        margin-top: 0.35rem !important;
    }
    .stButton > button, .stDownloadButton > button {
        width: 100% !important;
    }
    /* Keep sidebar full-readable overlay when opened on mobile */
    section[data-testid="stSidebar"] {
        max-width: 82vw !important;
        min-width: 240px !important;
    }
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# SVG Graphics (Rocket Logo, AI Brain Orb, Sparkle Badge, Progress Ring)
# ---------------------------------------------------------------------------
ROCKET_SVG = """
<svg width="38" height="38" viewBox="0 0 48 48" fill="none" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <linearGradient id="rk" x1="6" y1="42" x2="42" y2="6" gradientUnits="userSpaceOnUse">
      <stop stop-color="#3b82f6"/>
      <stop offset="0.55" stop-color="#6366f1"/>
      <stop offset="1" stop-color="#a855f7"/>
    </linearGradient>
  </defs>
  <path d="M29 7C34.5 7 39 7 41 7C41 9 41 13.5 41 19C38 25 32 30 25 33L15 23C18 16 23 10 29 7Z" fill="url(#rk)"/>
  <circle cx="30" cy="18" r="3.6" fill="#0b1124" stroke="#bae6fd" stroke-width="1.6"/>
  <path d="M15 23L9 25L13 31L23 35L25 33L15 23Z" fill="#60a5fa" opacity="0.9"/>
  <path d="M13 31C10 33 8 38 7 41C10 40 15 38 17 35L13 31Z" fill="#38bdf8"/>
</svg>
"""

AI_ORB_SVG = """
<svg class="ai-orb" width="112" height="112" viewBox="0 0 120 120" fill="none" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <linearGradient id="orbGrad" x1="12" y1="12" x2="108" y2="108" gradientUnits="userSpaceOnUse">
      <stop stop-color="#38bdf8"/>
      <stop offset="0.5" stop-color="#6366f1"/>
      <stop offset="1" stop-color="#c084fc"/>
    </linearGradient>
    <radialGradient id="orbBg" cx="50%" cy="50%" r="50%">
      <stop offset="0%" stop-color="rgba(99,102,241,0.34)"/>
      <stop offset="100%" stop-color="rgba(6,10,24,0.05)"/>
    </radialGradient>
  </defs>
  <circle cx="60" cy="60" r="46" fill="url(#orbBg)"/>
  <ellipse cx="60" cy="60" rx="54" ry="18" transform="rotate(-18 60 60)" stroke="url(#orbGrad)" stroke-width="2" opacity="0.72"/>
  <ellipse cx="60" cy="60" rx="52" ry="16" transform="rotate(22 60 60)" stroke="#38bdf8" stroke-width="1.3" opacity="0.45"/>
  <circle cx="60" cy="60" r="39" stroke="url(#orbGrad)" stroke-width="2.6" stroke-dasharray="6 4"/>
  <circle cx="60" cy="60" r="31" stroke="#60a5fa" stroke-width="1.4" opacity="0.75"/>
  <path d="M46 43C41 43 38 47 38 52C36 53 35 56 36 59C35 63 36 67 39 69C39 74 43 77 48 77C52 77 55 75 57 72V48C55 45 51 43 46 43Z" stroke="url(#orbGrad)" stroke-width="2.4" fill="rgba(56,189,248,0.08)"/>
  <path d="M74 43C79 43 82 47 82 52C84 53 85 56 84 59C85 63 84 67 81 69C81 74 77 77 72 77C68 77 65 75 63 72V48C65 45 69 43 74 43Z" stroke="url(#orbGrad)" stroke-width="2.4" fill="rgba(168,85,247,0.10)"/>
  <rect x="46" y="49" width="28" height="22" rx="6" fill="#0b1124" stroke="url(#orbGrad)" stroke-width="1.8"/>
  <text x="60" y="65" text-anchor="middle" fill="#e0f2fe" font-family="Plus Jakarta Sans, sans-serif" font-weight="800" font-size="14">AI</text>
  <circle cx="15" cy="48" r="2.6" fill="#38bdf8"/>
  <circle cx="105" cy="72" r="2.6" fill="#c084fc"/>
  <circle cx="76" cy="14" r="2.2" fill="#818cf8"/>
</svg>
"""


def _progress_ring_svg(pct: int, caption: str) -> str:
    pct_clamped = max(0, min(100, int(pct)))
    radius = 40
    circumference = 2 * 3.14159265 * radius
    offset = circumference * (1.0 - pct_clamped / 100.0)
    return f"""
    <svg width="112" height="112" viewBox="0 0 112 112">
      <defs>
        <linearGradient id="ringGrad" x1="0" y1="0" x2="112" y2="112" gradientUnits="userSpaceOnUse">
          <stop stop-color="#8b5cf6"/>
          <stop offset="1" stop-color="#38bdf8"/>
        </linearGradient>
      </defs>
      <circle cx="56" cy="56" r="{radius}" stroke="rgba(148,163,184,0.18)" stroke-width="9" fill="none"/>
      <circle cx="56" cy="56" r="{radius}" stroke="url(#ringGrad)" stroke-width="9" fill="none"
              stroke-linecap="round"
              stroke-dasharray="{circumference:.1f}"
              stroke-dashoffset="{offset:.1f}"
              transform="rotate(-90 56 56)"/>
      <text x="56" y="53" text-anchor="middle" fill="#f8fafc" font-family="Plus Jakarta Sans, sans-serif" font-size="21" font-weight="800">{pct_clamped}%</text>
      <text x="56" y="69" text-anchor="middle" fill="#94a3b8" font-family="Inter, sans-serif" font-size="9.5">{html.escape(caption)}</text>
    </svg>
    """


# ---------------------------------------------------------------------------
# Helpers & Database
# ---------------------------------------------------------------------------
settings = get_settings()
db = Database(settings.database_path)
db.seed_from_json_if_empty(settings.output_json_path)


def _esc(val: Any) -> str:
    return html.escape(str(val or ""))


def _html(markup: str) -> None:
    """Render raw HTML safely without CommonMark 4-space indentation turning lines into <pre><code>."""
    compact = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(compact, unsafe_allow_html=True)


def _compact_num(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return str(n)


def _brand_avatar(domain: str, name: str | None) -> tuple[str, str]:
    d = domain.lower()
    if "postman" in d:
        return "background:linear-gradient(135deg,#fb923c,#ef4444);", "P"
    if "supabase" in d:
        return "background:linear-gradient(135deg,#10b981,#06b6d4);", "⚡"
    if "vapi" in d:
        return "background:linear-gradient(135deg,#0f172a,#1e3a5f);border:1px solid #38bdf8;", "V"
    letter = (name or domain or "?")[0].upper()
    return "background:linear-gradient(135deg,#7c3aed,#2563eb);", letter


def _short_industry(industry: str | None) -> str:
    if not industry:
        return "Tech Company"
    return industry.split("&")[0].strip()[:26]


def _short_linkedin(url: str) -> str:
    return url.replace("https://www.", "").replace("https://", "").replace("http://", "").rstrip("/")


def _status_badge(status: str) -> str:
    st_low = (status or "unknown").lower()
    cls = {
        "success": "badge-success",
        "partial": "badge-partial",
        "blocked": "badge-blocked",
        "failed": "badge-failed",
    }.get(st_low, "badge-fallback")
    return f'<span class="badge {cls}">{_esc(st_low.upper())}</span>'


def _mode_badge(mode: str) -> str:
    if mode == "openai_llm":
        return '<span class="badge badge-llm">OPENAI LLM</span>'
    if mode == "extractive_fallback":
        return '<span class="badge badge-fallback">EXTRACTIVE FALLBACK</span>'
    return '<span class="badge badge-partial">NONE</span>'


def _kpi_tile(icon: str, icon_bg: str, value: str, label: str, tint_cls: str) -> str:
    return f"""
    <div class="kpi-strip-card {tint_cls}">
        <div class="kpi-icon-box" style="{icon_bg}">{icon}</div>
        <div>
            <div class="kpi-num">{_esc(value)}</div>
            <div class="kpi-lbl">{_esc(label)}</div>
        </div>
    </div>
    """


def _subhero(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="subhero">
            <h1>{_esc(title)}</h1>
            <p>{_esc(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _plotly_layout(fig: go.Figure, title: str = "", height: int = 300) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        title=dict(text=title, font=dict(color="#f1f5f9", size=14, family="Plus Jakarta Sans")) if title else None,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e2e8f0", family="Inter", size=11),
        height=height,
        margin=dict(l=32, r=18, t=38 if title else 14, b=28),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#e2e8f0")),
    )
    fig.update_xaxes(
        gridcolor="rgba(148,163,184,0.10)",
        zerolinecolor="rgba(148,163,184,0.15)",
        tickfont=dict(color="#94a3b8", size=10.5),
        title_font=dict(color="#cbd5e1", size=11),
    )
    fig.update_yaxes(
        gridcolor="rgba(148,163,184,0.10)",
        zerolinecolor="rgba(148,163,184,0.15)",
        tickfont=dict(color="#94a3b8", size=10.5),
        title_font=dict(color="#cbd5e1", size=11),
    )
    return fig


def _render_confidence_gauge(score: float) -> go.Figure:
    color = "#10b981" if score >= 0.72 else "#f59e0b" if score >= 0.45 else "#f43f5e"
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=round(score * 100, 1),
            number={"suffix": "%", "font": {"color": "#f8fafc", "size": 28}},
            title={"text": "Confidence Score", "font": {"color": "#cbd5e1", "size": 12}},
            gauge={
                "axis": {
                    "range": [0, 100],
                    "tickcolor": "#94a3b8",
                    "tickfont": {"color": "#cbd5e1", "size": 10},
                },
                "bar": {"color": color},
                "bgcolor": "rgba(30,41,59,0.65)",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 45], "color": "rgba(244,63,94,0.16)"},
                    {"range": [45, 72], "color": "rgba(245,158,11,0.16)"},
                    {"range": [72, 100], "color": "rgba(16,185,129,0.18)"},
                ],
            },
        )
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e2e8f0"),
        height=215,
        margin=dict(l=38, r=44, t=40, b=14),
    )
    return fig


def _go_to(page: str, domain: str | None = None) -> None:
    st.session_state["nav_page"] = page
    if domain:
        st.session_state["selected_domain"] = domain


# ---------------------------------------------------------------------------
# Sidebar Navigation (clean button-based nav — zero radio dots/labels)
# ---------------------------------------------------------------------------
with st.sidebar:
    _html(
        f"""
        <div class="sb-brand">
        {ROCKET_SVG}
        <div class="sb-brand-name">LeadIntel <span class="ai-grad">AI</span></div>
        <p class="sb-tagline">Smarter Leads.<br/>Bigger Opportunities.</p>
        </div>
        """
    )

    for item in NAV_ITEMS:
        is_active = st.session_state["nav_page"] == item
        st.button(
            NAV_LABELS[item],
            key=f"sb_nav_{item}",
            type="primary" if is_active else "secondary",
            width="stretch",
            on_click=_go_to,
            args=(item, None),
        )

    _html(
        """
        <div class="sb-powered">
        <div style="width:36px;height:36px;border-radius:10px;background:linear-gradient(135deg,#a855f7,#3b82f6);display:flex;align-items:center;justify-content:center;font-size:1.15rem;flex-shrink:0;">✨</div>
        <div>
        <p class="sb-powered-title">Powered by<br/>Agentic AI</p>
        <p class="sb-powered-sub">Turn Websites into Actionable Insights</p>
        </div>
        </div>
        """
    )

# ---------------------------------------------------------------------------
# Shared Live Data
# ---------------------------------------------------------------------------
latest_companies: List[CompanyIntelligence] = db.get_latest_companies()
analytics: Dict[str, Any] = db.get_analytics_summary()
runs_history: List[Dict[str, Any]] = db.list_runs(limit=50)
selected_page = st.session_state["nav_page"]

# Compute live latest-snapshot stats (100% honest, straight from SQLite)
latest_success = sum(1 for c in latest_companies if c.status == "success")
latest_failed = sum(1 for c in latest_companies if c.status in {"failed", "blocked"})
total_contacts = sum(len(c.public_emails) for c in latest_companies) + analytics["total_leadership"]
token_display = _compact_num(
    analytics["total_tokens"] if analytics["total_tokens"] > 0 else analytics["total_clean_tokens"]
)
token_label = "API Tokens Used" if analytics["total_tokens"] > 0 else "Clean Ctx Tokens"

# ===========================================================================
# 1. OVERVIEW (Matching Uploaded Reference Layout)
# ===========================================================================
if selected_page == "Overview":
    # Top-right status pill + avatar
    st.markdown(
        """
        <div class="topbar-right">
            <span class="online-pill"><span class="online-dot"></span> Online</span>
            <span class="avatar-circle">LI</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Hero Section
    engine_label = (
        f"OpenAI {settings.openai_model}" if settings.has_openai_key else "Grounded Extractive"
    )
    _html(
        f"""
        <div class="hero-wrap">
        <div class="hero-left">
        {AI_ORB_SVG}
        <div>
        <p class="hero-greet">Autonomous B2B Intelligence Platform 👋</p>
        <h1 class="hero-brand">LeadIntel <span class="ai-grad">AI</span></h1>
        <p class="hero-role">Autonomous Company Intelligence &amp; Lead Enrichment Agent</p>
        <p class="hero-desc">Discover. Analyze. Enrich. Turn company websites into verified business intelligence with Playwright, BeautifulSoup, Pydantic, and AI.</p>
        </div>
        </div>
        <div class="hero-right">
        <div class="hero-pill">⚡ AI-Powered &nbsp;|&nbsp; {_esc(engine_label)} &nbsp;|&nbsp; Production Ready</div>
        <div class="hero-script">Smarter Research. Greater Insights.</div>
        </div>
        </div>
        """
    )

    # 7-Column Glowing KPI Row
    kcols = st.columns(7, gap="small")
    kpi_specs = [
        ("🏢", "background:rgba(99,102,241,0.28);", str(len(latest_companies)), "Companies\nProcessed", "tint-indigo"),
        ("✓", "background:rgba(16,185,129,0.26);color:#34d399;font-weight:800;", str(latest_success), "Successful\nExtractions", "tint-emerald"),
        ("⚠", "background:rgba(244,63,94,0.24);color:#fb7185;", str(latest_failed), "Failed /\nBlocked", "tint-rose"),
        ("👥", "background:rgba(56,189,248,0.24);color:#38bdf8;", str(total_contacts), "Verified\nContacts", "tint-blue"),
        ("★", "background:rgba(245,158,11,0.24);color:#fbbf24;", f"{analytics['avg_confidence']:.2f}", "Avg\nConfidence", "tint-amber"),
        ("🗄️", "background:rgba(168,85,247,0.26);color:#c084fc;", token_display, token_label, "tint-purple"),
        ("$", "background:rgba(16,185,129,0.26);color:#34d399;font-weight:800;", f"${analytics['total_cost_usd']:.2f}", "Est. API\nCost", "tint-teal"),
    ]
    for col, (ico, bg, val, lbl, tint) in zip(kcols, kpi_specs):
        with col:
            st.markdown(_kpi_tile(ico, bg, val, lbl, tint), unsafe_allow_html=True)

    st.write("")

    # 3-Column Interactive Command Row
    mid_l, mid_m, mid_r = st.columns([1.35, 1.15, 0.98], gap="medium")

    # Panel 1: Run Your AI Agent
    with mid_l:
        with st.container(border=True):
            _html(
                """
                <div class="panel-title">🚀 Run Your AI Agent</div>
                <div class="panel-sub">Enter company domains to start intelligent research</div>
                """
            )
            in_col, btn_col = st.columns([1.75, 1.1], gap="small")
            with in_col:
                quick_domains = st.text_input(
                    "Domains",
                    value="postman.com, supabase.com, vapi.ai",
                    placeholder="e.g. postman.com, supabase.com, vapi.ai",
                    label_visibility="collapsed",
                    key="quick_domains_input",
                )
            with btn_col:
                start_clicked = st.button("▶ Start Agent", type="primary", width="stretch", key="quick_start_btn")

            st.markdown(
                '<div style="display:flex;justify-content:space-between;align-items:center;margin-top:0.45rem;font-size:0.75rem;color:#94a3b8;">'
                '<span>+ Add any public domain (SSRF guarded)</span>'
                f'<span style="color:#a78bfa;">{settings.crawl_max_pages_per_domain} pages max</span>'
                "</div>",
                unsafe_allow_html=True,
            )

            status_placeholder = st.empty()
            if start_clicked:
                parsed = parse_domain_batch([quick_domains])
                if not parsed:
                    status_placeholder.error("Enter at least one valid domain.")
                else:
                    pbar = status_placeholder.progress(0.0, text="Validating domains...")
                    run_logs: List[str] = []

                    def _quick_cb(msg: str, frac: float) -> None:
                        pbar.progress(max(0.0, min(1.0, frac)), text=msg[:85])
                        run_logs.append(msg)

                    wf = LeadIntelWorkflow(settings=settings)
                    wf.run(
                        domains=parsed,
                        use_playwright=settings.crawl_use_playwright,
                        max_pages=min(5, settings.crawl_max_pages_per_domain),
                        prefer_llm=settings.has_openai_key,
                        verify_dns=True,
                        persist_db=True,
                        export_files=True,
                        progress_callback=_quick_cb,
                    )
                    st.session_state["last_run_logs"] = run_logs
                    st.session_state["last_run_progress"] = 100
                    st.rerun()

    # Panel 2: Agent Execution Status
    with mid_m:
        with st.container(border=True):
            has_data = len(latest_companies) > 0
            ring_pct = 100 if has_data else 0
            ring_cap = "Completed" if has_data else "Ready"
            state_badge = "● Completed" if has_data else "● Ready"
            state_color = "#34d399" if has_data else "#38bdf8"

            steps = [
                ("Validating domains...", has_data),
                ("Launching browser...", has_data),
                ("Crawling websites...", has_data),
                ("Extracting information...", has_data),
                ("Generating structured JSON...", has_data),
            ]
            rows_html = "".join(
                f'<div class="exec-row">'
                + ('<span class="exec-check">✓</span>' if done else '<span class="exec-ring"></span>')
                + f"<span>{_esc(text)}</span></div>"
                for text, done in steps
            )
            _html(
                f"""
                <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.45rem;">
                <div class="panel-title">💓 Agent Execution Status</div>
                <span style="font-size:0.74rem;font-weight:600;color:{state_color};">{state_badge}</span>
                </div>
                <div style="display:flex;align-items:center;justify-content:space-between;gap:0.5rem;">
                <div>{rows_html}</div>
                <div style="flex-shrink:0;">{_progress_ring_svg(ring_pct, ring_cap)}</div>
                </div>
                """
            )

    # Panel 3: Analytics Overview (smooth glowing spline area chart)
    with mid_r:
        with st.container(border=True):
            st.markdown(
                """
                <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.2rem;">
                    <div class="panel-title">📈 Analytics Overview</div>
                    <span style="font-size:0.7rem;color:#cbd5e1;background:rgba(30,41,59,0.85);padding:0.18rem 0.55rem;border-radius:7px;border:1px solid rgba(148,163,184,0.2);">Live Run</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if latest_companies:
                x_labels = [c.company_name or c.domain for c in latest_companies]
                y_scores = [round(c.confidence_score * 100, 1) for c in latest_companies]
                fig_ov = go.Figure()
                fig_ov.add_trace(
                    go.Scatter(
                        x=x_labels,
                        y=y_scores,
                        mode="lines+markers",
                        line=dict(color="#818cf8", width=3, shape="spline"),
                        marker=dict(size=9, color="#38bdf8", line=dict(color="#ffffff", width=1.6)),
                        fill="tozeroy",
                        fillcolor="rgba(99, 102, 241, 0.22)",
                        hovertemplate="<b>%{x}</b><br>Confidence: %{y:.1f}%<extra></extra>",
                    )
                )
                fig_ov.update_yaxes(range=[0, 112], title="")
                fig_ov.update_xaxes(title="", range=[-0.3, len(x_labels) - 0.7])
                fig_ov.update_traces(cliponaxis=False)
                st.plotly_chart(_plotly_layout(fig_ov, "", height=150), width="stretch", config={"displayModeBar": False})
            else:
                st.caption("Run the agent to view live confidence analytics.")

    st.write("")

    # Bottom Section: Company Intelligence Results
    with st.container(border=True):
        hdr_l, hdr_j, hdr_c = st.columns([2.8, 0.95, 0.95], gap="small")
        with hdr_l:
            st.markdown(
                """
                <div class="panel-title">🗄️ Company Intelligence Results</div>
                <div class="panel-sub">Detailed insights extracted from real company websites (zero fabrication policy)</div>
                """,
                unsafe_allow_html=True,
            )
        json_payload = records_to_json_string(latest_companies, metadata={"source": "LeadIntel AI Dashboard"})
        csv_payload = records_to_csv_string(latest_companies)
        with hdr_j:
            st.download_button(
                "⬇ Download JSON",
                data=json_payload.encode("utf-8"),
                file_name="output.json",
                mime="application/json",
                type="primary",
                width="stretch",
                key="ov_dl_json",
            )
        with hdr_c:
            st.download_button(
                "⬇ Download CSV",
                data=csv_payload.encode("utf-8"),
                file_name="output.csv",
                mime="text/csv",
                type="secondary",
                width="stretch",
                key="ov_dl_csv",
            )

        if not latest_companies:
            st.info("No company results yet. Enter domains in **Run Your AI Agent** above and click **Start Agent**.")
        else:
            # Render cards in rows of 3
            for start_i in range(0, len(latest_companies), 3):
                row_slice = latest_companies[start_i : start_i + 3]
                ccols = st.columns(3, gap="medium")
                for col, comp in zip(ccols, row_slice):
                    bg_style, glyph = _brand_avatar(comp.domain, comp.company_name)
                    email_str = comp.public_emails[0] if comp.public_emails else "Not publicly listed"
                    li_url = comp.linkedin_urls[0] if comp.linkedin_urls else ""
                    li_html = (
                        f'<a href="{_esc(li_url)}" target="_blank">🔗 {_esc(_short_linkedin(li_url))}</a>'
                        if li_url
                        else "<span>🔗 Not listed</span>"
                    )
                    overview_txt = comp.company_overview or "No public overview extracted from crawled pages."
                    conf_color = (
                        "background:rgba(16,185,129,0.18);border-color:rgba(16,185,129,0.45);color:#6ee7b7;"
                        if comp.confidence_score >= 0.72
                        else "background:rgba(245,158,11,0.18);border-color:rgba(245,158,11,0.45);color:#fcd34d;"
                    )
                    with col:
                        _html(
                            f"""
                            <div class="comp-card">
                            <div>
                            <div class="comp-head">
                            <div style="display:flex;align-items:center;gap:0.55rem;min-width:0;flex:1;">
                            <div class="comp-logo" style="{bg_style}">{_esc(glyph)}</div>
                            <div style="min-width:0;overflow:hidden;">
                            <div style="font-family:'Plus Jakarta Sans',sans-serif;font-weight:700;font-size:0.98rem;color:#f8fafc;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">
                            {_esc(comp.company_name or comp.domain)} <span style="color:#34d399;font-size:0.8rem;">✔</span>
                            </div>
                            <div style="font-size:0.71rem;color:#94a3b8;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">
                            {_esc(comp.domain)} · {_esc(_short_industry(comp.industry))}
                            </div>
                            </div>
                            </div>
                            <span class="conf-pill" style="{conf_color}">{comp.confidence_score:.2f}</span>
                            </div>
                            <div class="comp-overview">{_esc(overview_txt)}</div>
                            </div>
                            <div class="comp-meta">
                            <span>✉️ {_esc(email_str)}</span>
                            {li_html}
                            </div>
                            </div>
                            """
                        )
                        st.button(
                            "View Details →",
                            key=f"vd_{comp.domain}",
                            type="tertiary",
                            on_click=_go_to,
                            args=("Company Intelligence", comp.domain),
                        )

# ===========================================================================
# 2. COMPANY DISCOVERY
# ===========================================================================
elif selected_page == "Company Discovery":
    _subhero(
        "Company Discovery & Safety Validator",
        "Validate domains, enforce SSRF/private-network protection, and inspect pages discovered across company websites.",
    )
    col_a, col_b = st.columns([1.2, 1], gap="medium")
    with col_a:
        with st.container(border=True):
            st.markdown('<div class="section-kicker">Batch Domain Validator</div>', unsafe_allow_html=True)
            raw_input = st.text_area(
                "Enter one or more domains (comma or newline separated)",
                value="\n".join(DEFAULT_TEST_DOMAINS + ["localhost", "192.168.1.1"]),
                height=135,
            )
            verify_dns = st.checkbox("Perform live DNS SSRF resolution check", value=False)
            if st.button("Validate Domains", type="primary"):
                batch = parse_domain_batch([raw_input])
                rows = []
                for item in batch:
                    res = validate_domain(item, verify_dns=verify_dns)
                    rows.append(
                        {
                            "Input": item,
                            "Valid": "✅ Allowed" if res.is_valid else "🛑 Blocked",
                            "Normalized Domain": res.normalized_domain or "—",
                            "Canonical URL": res.canonical_url or "—",
                            "Reason": res.error or "Safe public domain",
                        }
                    )
                st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    with col_b:
        st.markdown(
            """
            <div class="panel" style="min-height:252px;">
                <div class="section-kicker">Autonomous Page Discovery Targets</div>
                <p style="color:#cbd5e1;font-size:0.88rem;line-height:1.5;">
                    The crawler scores homepage links and prioritizes high-signal business pages while skipping non-primary subdomains (<code>docs.</code>, <code>blog.</code>, <code>status.</code>, <code>security.</code>) and deduplicating URLs:
                </p>
                <div style="margin-top:0.55rem;">
                    <span class="chip">Homepage</span>
                    <span class="chip">About / Story</span>
                    <span class="chip">Leadership</span>
                    <span class="chip">Team / People</span>
                    <span class="chip">Company</span>
                    <span class="chip">Pricing</span>
                    <span class="chip">Products / Platform</span>
                    <span class="chip">Contact / Sales</span>
                </div>
                <div class="soft-hr"></div>
                <p style="color:#94a3b8;font-size:0.8rem;margin:0;">
                    SSRF protection blocks <code>localhost</code>, loopback (<code>127.0.0.1</code>, <code>::1</code>), RFC1918 private subnets, cloud metadata endpoints, URL credentials, non-HTTP schemes, and non-standard ports.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if latest_companies:
        st.write("")
        st.markdown('<div class="section-kicker">Discovered &amp; Crawled Source Pages</div>', unsafe_allow_html=True)
        page_rows = [
            {
                "Domain": c.domain,
                "Page Type": s.page_type.title(),
                "HTTP": s.http_status,
                "Engine": s.render_engine,
                "Clean Chars": s.char_count,
                "Est. Tokens": s.tokens_estimate,
                "URL": s.url,
            }
            for c in latest_companies
            for s in c.source_references
        ]
        st.dataframe(pd.DataFrame(page_rows), width="stretch", hide_index=True)

# ===========================================================================
# 3. RUN AI AGENT
# ===========================================================================
elif selected_page == "Run AI Agent":
    _subhero(
        "Run Autonomous AI Agent",
        "Execute the full 12-step LeadIntel AI workflow live with Playwright rendering, HTML-to-Markdown optimization, Pydantic validation, and SQLite/JSON/CSV export.",
    )
    with st.container(border=True):
        with st.form("run_agent_form"):
            domains_text = st.text_area(
                "Target Company Domains (one per line or comma-separated)",
                value="\n".join(DEFAULT_TEST_DOMAINS),
                height=115,
            )
            opt1, opt2, opt3 = st.columns(3)
            with opt1:
                use_pw = st.checkbox("Use Playwright Browser Automation", value=settings.crawl_use_playwright)
            with opt2:
                max_pages = st.slider("Max Pages per Domain", 1, 10, min(6, settings.crawl_max_pages_per_domain))
            with opt3:
                prefer_llm = st.checkbox("Use OpenAI LLM Extraction", value=settings.has_openai_key)
            verify_dns_run = st.checkbox("Enforce live DNS SSRF protection", value=True)
            submitted = st.form_submit_button("▶ Launch Autonomous Agent", type="primary")

    if not settings.has_openai_key:
        st.info(
            "`OPENAI_API_KEY` is not set in `.env`. The agent crawls real sites using **Grounded Extractive Fallback** "
            "(zero fabricated data). Add your key in `.env` for full OpenAI LLM synthesis."
        )

    if submitted:
        domain_list = parse_domain_batch([domains_text])
        if not domain_list:
            st.error("Please provide at least one valid domain.")
        else:
            progress_bar = st.progress(0.0, text="Initializing LeadIntel AI pipeline...")
            log_box = st.empty()
            logs: List[str] = []

            def _on_progress(msg: str, frac: float) -> None:
                progress_bar.progress(max(0.0, min(1.0, frac)), text=msg[:110])
                logs.append(msg)
                log_box.code("\n".join(logs[-18:]), language="text")

            with st.spinner("Executing 12-step autonomous company intelligence workflow..."):
                wf = LeadIntelWorkflow(settings=settings)
                run_result = wf.run(
                    domains=domain_list,
                    use_playwright=use_pw,
                    max_pages=max_pages,
                    prefer_llm=prefer_llm,
                    verify_dns=verify_dns_run,
                    persist_db=True,
                    export_files=True,
                    progress_callback=_on_progress,
                )

            s = run_result.summary
            progress_bar.progress(1.0, text=f"Completed {s.run_id} in {s.duration_seconds:.1f}s")
            st.success(
                f"Run `{s.run_id}` completed in **{s.duration_seconds:.1f}s** — "
                f"**{s.succeeded}** succeeded, **{s.partial}** partial, **{s.blocked}** blocked, **{s.failed}** failed."
            )
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Domain": c.domain,
                            "Company": c.company_name or "—",
                            "Status": c.status.upper(),
                            "Mode": c.extraction_mode,
                            "Confidence": f"{c.confidence_score:.2f}",
                            "Pages": c.pages_crawled_count,
                            "Emails": len(c.public_emails),
                            "LinkedIn": len(c.linkedin_urls),
                            "Leadership": len(c.leadership),
                            "Tokens": c.token_usage.total_tokens,
                            "Cost ($)": f"{c.token_usage.estimated_cost_usd:.6f}",
                        }
                        for c in run_result.companies
                    ]
                ),
                width="stretch",
                hide_index=True,
            )

# ===========================================================================
# 4. COMPANY INTELLIGENCE
# ===========================================================================
elif selected_page == "Company Intelligence":
    _subhero(
        "Company Intelligence Profiles",
        "Deep-dive verified profiles with business overview, products, ICP, contacts, leadership, confidence breakdown, and source URLs.",
    )
    if not latest_companies:
        st.info("No extracted profiles yet. Launch a run on **Overview** or **Run AI Agent**.")
    else:
        f1, f2 = st.columns([2, 1])
        with f1:
            search_q = st.text_input("Search company, industry, or product", placeholder="e.g., Postman, Postgres, Voice AI...")
        with f2:
            status_filter = st.selectbox("Filter by status", ["All", "success", "partial", "blocked", "failed"])

        filtered = [
            c
            for c in latest_companies
            if (status_filter == "All" or c.status == status_filter)
            and (
                not search_q.strip()
                or search_q.lower()
                in " ".join([c.domain, c.company_name or "", c.industry or "", c.company_overview or "", " ".join(c.products_and_services)]).lower()
            )
        ]

        if not filtered:
            st.warning("No companies match your filter.")
        else:
            default_idx = 0
            target_dom = st.session_state.get("selected_domain")
            if target_dom:
                for i, c in enumerate(filtered):
                    if c.domain == target_dom:
                        default_idx = i
                        break

            choice_idx = st.selectbox(
                "Select company profile",
                options=range(len(filtered)),
                index=default_idx,
                format_func=lambda i: f"{filtered[i].company_name or filtered[i].domain} ({filtered[i].domain}) — {filtered[i].confidence_score:.2f} confidence",
            )
            comp = filtered[choice_idx]
            st.session_state["selected_domain"] = comp.domain

            head_l, head_r = st.columns([2.15, 1], gap="medium")
            with head_l:
                products_html = (
                    "".join(f'<span class="chip">{_esc(p)}</span>' for p in comp.products_and_services)
                    if comp.products_and_services
                    else '<span style="color:#94a3b8;font-style:italic;">Not publicly listed on crawled pages</span>'
                )
                aud_html = (
                    "".join(f'<span class="chip chip-aud">{_esc(a)}</span>' for a in comp.target_audience)
                    if comp.target_audience
                    else '<span style="color:#94a3b8;font-style:italic;">Not explicitly identified</span>'
                )
                bg_style, glyph = _brand_avatar(comp.domain, comp.company_name)
                st.markdown(
                    f"""
                    <div class="panel">
                        <div style="display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:0.65rem;">
                            <div style="display:flex;align-items:center;gap:0.85rem;">
                                <div class="comp-logo" style="{bg_style}width:48px;height:48px;font-size:1.25rem;">{_esc(glyph)}</div>
                                <div>
                                    <h2 style="margin:0;font-size:1.5rem;color:#f8fafc;">{_esc(comp.company_name or comp.domain)}</h2>
                                    <a href="{_esc(comp.website_url)}" target="_blank" style="font-size:0.86rem;text-decoration:none;">{_esc(comp.domain)} ↗</a>
                                    <div style="color:#a78bfa;font-size:0.83rem;font-weight:600;margin-top:0.12rem;">{_esc(comp.industry or "Industry not clearly identified")}</div>
                                </div>
                            </div>
                            <div>{_status_badge(comp.status)}{_mode_badge(comp.extraction_mode)}</div>
                        </div>
                        <div class="soft-hr"></div>
                        <div class="section-kicker">Business Overview</div>
                        <p style="color:#e2e8f0;font-size:0.92rem;line-height:1.58;">{_esc(comp.company_overview or "Not publicly available from crawled pages.")}</p>
                        <div class="section-kicker" style="margin-top:0.85rem;">Products &amp; Services</div>
                        <div>{products_html}</div>
                        <div class="section-kicker" style="margin-top:0.85rem;">Target Audience</div>
                        <div>{aud_html}</div>
                        <div class="section-kicker" style="margin-top:0.85rem;">Ideal Customer Profile (ICP)</div>
                        <p style="color:#cbd5e1;font-size:0.88rem;margin-bottom:0;">{_esc(comp.ideal_customer_profile or "Insufficient public evidence to derive ICP.")}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            with head_r:
                with st.container(border=True):
                    st.plotly_chart(_render_confidence_gauge(comp.confidence_score), width="stretch")
                with st.container(border=True):
                    bd = comp.confidence_breakdown
                    bd_df = pd.DataFrame(
                        {
                            "Factor": ["Method", "Leadership", "Contacts", "Profile", "Crawl"],
                            "Score": [
                                bd.extraction_method_factor * 100,
                                bd.leadership_verification * 100,
                                bd.contact_verification * 100,
                                bd.core_profile_completeness * 100,
                                bd.crawl_coverage * 100,
                            ],
                        }
                    )
                    fig_bd = px.bar(
                        bd_df,
                        x="Score",
                        y="Factor",
                        orientation="h",
                        range_x=[0, 105],
                        color="Score",
                        color_continuous_scale=["#38bdf8", "#8b5cf6"],
                    )
                    fig_bd.update_layout(coloraxis_showscale=False)
                    st.plotly_chart(_plotly_layout(fig_bd, "Confidence Breakdown (%)", height=215), width="stretch")

            st.write("")
            d1, d2 = st.columns(2, gap="medium")
            with d1:
                emails_html = (
                    "".join(f'<div style="margin:0.22rem 0;"><code>{_esc(e)}</code></div>' for e in comp.public_emails)
                    if comp.public_emails
                    else '<div style="color:#94a3b8;font-size:0.85rem;font-style:italic;">Not publicly listed on crawled pages.</div>'
                )
                li_html = (
                    "".join(
                        f'<div style="margin:0.24rem 0;"><a href="{_esc(u)}" target="_blank" style="text-decoration:none;word-break:break-all;">{_esc(u)} ↗</a></div>'
                        for u in comp.linkedin_urls
                    )
                    if comp.linkedin_urls
                    else '<div style="color:#94a3b8;font-size:0.85rem;font-style:italic;">Not found on crawled pages.</div>'
                )
                st.markdown(
                    f"""
                    <div class="panel" style="min-height:180px;">
                        <div class="section-kicker">Public Contacts &amp; LinkedIn</div>
                        <div style="font-size:0.82rem;font-weight:600;color:#e2e8f0;margin-top:0.45rem;">Public Business Emails</div>
                        {emails_html}
                        <div style="font-size:0.82rem;font-weight:600;color:#e2e8f0;margin-top:0.75rem;">Public LinkedIn URLs</div>
                        {li_html}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            with d2:
                lead_html = (
                    "".join(
                        f'<div style="margin:0.3rem 0;color:#e2e8f0;font-size:0.88rem;"><strong>{_esc(m.name)}</strong> <span style="color:#94a3b8;">— {_esc(m.title)}</span>'
                        + (f' · <a href="{_esc(m.linkedin_url)}" target="_blank">LinkedIn ↗</a>' if m.linkedin_url else "")
                        + "</div>"
                        for m in comp.leadership
                    )
                    if comp.leadership
                    else '<div style="color:#94a3b8;font-size:0.85rem;font-style:italic;">No leadership names publicly listed on crawled pages (zero fabrication policy).</div>'
                )
                gaps_block = ""
                if comp.data_gaps:
                    gaps_html = "".join(f'<span class="chip chip-gap">{_esc(g)}</span>' for g in comp.data_gaps)
                    gaps_block = f'<div class="soft-hr"></div><div class="section-kicker">Identified Data Gaps</div><div>{gaps_html}</div>'
                st.markdown(
                    f"""
                    <div class="panel" style="min-height:180px;">
                        <div class="section-kicker">Leadership &amp; Key People</div>
                        <div style="margin-top:0.45rem;">{lead_html}</div>
                        {gaps_block}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.write("")
            with st.expander(f"🔎 Source References ({len(comp.source_references)} crawled pages) & Telemetry"):
                if comp.source_references:
                    st.dataframe(pd.DataFrame([s.model_dump() for s in comp.source_references]), width="stretch", hide_index=True)
                tc1, tc2, tc3, tc4 = st.columns(4)
                tc1.metric("Raw HTML Tokens (Est.)", f"{comp.token_usage.raw_tokens_before_cleaning:,}")
                tc2.metric("Optimized Context Tokens", f"{comp.token_usage.tokens_after_cleaning:,}")
                tc3.metric("OpenAI API Tokens Used", f"{comp.token_usage.total_tokens:,}")
                tc4.metric("Estimated Cost", f"${comp.token_usage.estimated_cost_usd:.6f}")

# ===========================================================================
# 5. LEADERSHIP & CONTACTS
# ===========================================================================
elif selected_page == "Leadership & Contacts":
    _subhero(
        "Leadership & Contacts Directory",
        "Strictly verified public emails, LinkedIn company/profile URLs, and leadership members extracted from live company websites.",
    )
    tab1, tab2, tab3 = st.tabs(["Leadership Members", "Public Business Emails", "LinkedIn Directory"])
    with tab1:
        leaders = db.get_leadership_directory()
        if not leaders:
            st.info("No public leadership members found in crawled pages (zero fabrication policy).")
        else:
            q = st.text_input("Filter leaders by name, title, or company")
            df_lead = pd.DataFrame(leaders)
            if q.strip():
                df_lead = df_lead[df_lead.apply(lambda r: q.lower() in str(r.values).lower(), axis=1)]
            st.dataframe(df_lead, width="stretch", hide_index=True)
    with tab2:
        email_rows = []
        for c in latest_companies:
            if c.public_emails:
                for email in c.public_emails:
                    email_rows.append({"Company": c.company_name or c.domain, "Domain": c.domain, "Public Email": email, "Source": c.source_references[0].url if c.source_references else c.website_url})
            else:
                email_rows.append({"Company": c.company_name or c.domain, "Domain": c.domain, "Public Email": "Not publicly listed", "Source": c.website_url})
        st.dataframe(pd.DataFrame(email_rows), width="stretch", hide_index=True)
    with tab3:
        li_rows = []
        for c in latest_companies:
            if c.linkedin_urls:
                for url in c.linkedin_urls:
                    li_rows.append({"Company": c.company_name or c.domain, "Domain": c.domain, "Type": "Company Page" if "/company/" in url.lower() else "Profile", "LinkedIn URL": url})
            else:
                li_rows.append({"Company": c.company_name or c.domain, "Domain": c.domain, "Type": "—", "LinkedIn URL": "Not found on crawled pages"})
        st.dataframe(pd.DataFrame(li_rows), width="stretch", hide_index=True)

# ===========================================================================
# 6. EXTRACTION HISTORY
# ===========================================================================
elif selected_page == "Extraction History":
    _subhero(
        "Extraction History",
        "Audit trail of all autonomous agent runs stored in SQLite, including statuses, tokens, duration, and drill-down results.",
    )
    if not runs_history:
        st.info("No extraction runs recorded yet.")
    else:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Run ID": r["run_id"],
                        "Started (UTC)": r["started_at"][:19].replace("T", " "),
                        "Domains": ", ".join(r["domains_requested"]),
                        "Mode": r["extraction_mode"],
                        "OK": r["succeeded"],
                        "Partial": r["partial"],
                        "Blocked": r["blocked"],
                        "Failed": r["failed"],
                        "Tokens": r["total_tokens"],
                        "Cost ($)": round(float(r["total_cost_usd"] or 0.0), 6),
                        "Duration (s)": r["duration_seconds"],
                    }
                    for r in runs_history
                ]
            ),
            width="stretch",
            hide_index=True,
        )
        selected_run_id = st.selectbox("Inspect a specific run", [r["run_id"] for r in runs_history])
        b1, b2 = st.columns([4, 1])
        run_companies = db.get_companies_for_run(selected_run_id)
        with b1:
            st.caption(f"Showing {len(run_companies)} record(s) from `{selected_run_id}`.")
        with b2:
            if st.button("Delete Run", type="secondary"):
                db.delete_run(selected_run_id)
                st.rerun()
        if run_companies:
            st.dataframe(
                pd.DataFrame([record_to_csv_row(c) for c in run_companies])[
                    ["domain", "company_name", "status", "confidence_score", "extraction_mode", "pages_crawled_count", "total_tokens", "estimated_cost_usd"]
                ],
                width="stretch",
                hide_index=True,
            )

# ===========================================================================
# 7. TOKEN & COST ANALYTICS
# ===========================================================================
elif selected_page == "Token & Cost Analytics":
    _subhero(
        "Token & Cost Analytics",
        "Monitor HTML-to-Markdown token optimization savings, OpenAI API consumption, and projected costs across models.",
    )
    k1, k2, k3, k4 = st.columns(4, gap="small")
    with k1:
        st.markdown(_kpi_tile("🧱", "background:rgba(100,116,139,0.28);", _compact_num(analytics["total_raw_tokens"]), "Raw HTML Tokens\n(Before Cleaning)", "tint-indigo"), unsafe_allow_html=True)
    with k2:
        st.markdown(_kpi_tile("⚡", "background:rgba(168,85,247,0.28);color:#c084fc;", _compact_num(analytics["total_clean_tokens"]), f"Cleaned Tokens\n({analytics['token_savings_pct']:.1f}% Saved)", "tint-purple"), unsafe_allow_html=True)
    with k3:
        st.markdown(_kpi_tile("🤖", "background:rgba(56,189,248,0.26);color:#38bdf8;", _compact_num(analytics["total_tokens"]), "OpenAI API\nTokens Used", "tint-blue"), unsafe_allow_html=True)
    with k4:
        st.markdown(_kpi_tile("$", "background:rgba(16,185,129,0.26);color:#34d399;font-weight:800;", f"${analytics['total_cost_usd']:.6f}", "Total Est.\nAPI Cost", "tint-emerald"), unsafe_allow_html=True)

    st.write("")
    if latest_companies:
        tok_df = pd.DataFrame(
            [
                {
                    "Company": c.company_name or c.domain,
                    "Raw HTML Tokens": c.token_usage.raw_tokens_before_cleaning,
                    "Cleaned Markdown": c.token_usage.tokens_after_cleaning,
                }
                for c in latest_companies
            ]
        )
        cl, cr = st.columns(2, gap="medium")
        with cl:
            with st.container(border=True):
                fig_opt = go.Figure()
                fig_opt.add_bar(name="Raw HTML (est.)", x=tok_df["Company"], y=tok_df["Raw HTML Tokens"], marker_color="#475569")
                fig_opt.add_bar(name="Cleaned Markdown", x=tok_df["Company"], y=tok_df["Cleaned Markdown"], marker_color="#8b5cf6")
                fig_opt.update_layout(barmode="group")
                st.plotly_chart(_plotly_layout(fig_opt, "Token Optimization: Raw HTML vs Clean Markdown", height=300), width="stretch")
        with cr:
            with st.container(border=True):
                avg_prompt = max(1200, int(sum(c.token_usage.tokens_after_cleaning for c in latest_companies) / max(1, len(latest_companies))))
                est_rows = [
                    {
                        "Model": m,
                        "Input $/1M": f"${ip:.2f}",
                        "Output $/1M": f"${op:.2f}",
                        "Est. Cost / 100 Co. ($)": round(estimate_cost_usd(m, avg_prompt * 100, 450 * 100), 4),
                    }
                    for m, (ip, op) in MODEL_PRICING_PER_1M.items()
                ]
                est_df = pd.DataFrame(est_rows)
                fig_cost = px.bar(est_df, x="Model", y="Est. Cost / 100 Co. ($)", color="Est. Cost / 100 Co. ($)", color_continuous_scale=["#10b981", "#38bdf8", "#8b5cf6"])
                fig_cost.update_layout(coloraxis_showscale=False)
                st.plotly_chart(_plotly_layout(fig_cost, f"Projected Cost / 100 Companies (~{avg_prompt:,} input tok)", height=300), width="stretch")

        st.dataframe(est_df, width="stretch", hide_index=True)

# ===========================================================================
# 8. EXPORT REPORTS
# ===========================================================================
elif selected_page == "Export Reports":
    _subhero(
        "Export Reports",
        "Download structured JSON and analysis-ready CSV exports of your enriched company intelligence.",
    )
    if not latest_companies:
        st.info("No data to export yet.")
    else:
        scope = st.radio("Select dataset to export", ["Latest record per domain", "All records from a specific run"], horizontal=True)
        export_records = latest_companies
        if scope == "All records from a specific run" and runs_history:
            chosen_run = st.selectbox("Choose run", [r["run_id"] for r in runs_history])
            export_records = db.get_companies_for_run(chosen_run)

        json_str = records_to_json_string(export_records, metadata={"exported_from": "LeadIntel AI Dashboard", "scope": scope})
        csv_str = records_to_csv_string(export_records)

        b1, b2 = st.columns(2)
        with b1:
            st.download_button("⬇ Download output.json", json_str.encode("utf-8"), "output.json", "application/json", type="primary", width="stretch")
        with b2:
            st.download_button("⬇ Download output.csv", csv_str.encode("utf-8"), "output.csv", "text/csv", type="secondary", width="stretch")

        st.caption(f"Disk output paths: `{settings.output_json_path}` · `{settings.output_csv_path}`")
        t1, t2 = st.tabs(["CSV Preview", "JSON Preview"])
        with t1:
            st.dataframe(pd.DataFrame([record_to_csv_row(r) for r in export_records]), width="stretch", hide_index=True)
        with t2:
            st.code(json_str[:12000] + ("\n... [truncated preview]" if len(json_str) > 12000 else ""), language="json")

# ===========================================================================
# 9. SETTINGS
# ===========================================================================
elif selected_page == "Settings":
    _subhero(
        "Settings & Security Posture",
        "Inspect runtime configuration loaded securely from environment variables. API keys are masked and never exposed.",
    )
    pub = settings.public_summary()
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        st.markdown(
            f"""
            <div class="panel">
                <div class="section-kicker">AI &amp; LLM Configuration</div>
                <p style="color:#e2e8f0;margin:0.4rem 0;"><strong>OpenAI Status:</strong> {"Configured ✅" if pub["openai_configured"] else "Not configured (Grounded Fallback active)"}</p>
                <p style="color:#e2e8f0;margin:0.4rem 0;"><strong>API Key Preview:</strong> <code>{_esc(pub["openai_key_preview"])}</code></p>
                <p style="color:#e2e8f0;margin:0.4rem 0;"><strong>Model:</strong> <code>{_esc(pub["openai_model"])}</code></p>
                <p style="color:#e2e8f0;margin:0.4rem 0;"><strong>Max Retries / Timeout:</strong> {pub["openai_max_retries"]} / {pub["openai_timeout_seconds"]}s</p>
                <p style="color:#e2e8f0;margin:0.4rem 0;"><strong>Token Budget:</strong> {pub["max_total_llm_tokens"]:,} tokens/domain</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class="panel">
                <div class="section-kicker">Crawler &amp; Security Controls</div>
                <p style="color:#e2e8f0;margin:0.4rem 0;"><strong>Playwright Automation:</strong> {"Enabled" if pub["crawl_use_playwright"] else "Disabled"}</p>
                <p style="color:#e2e8f0;margin:0.4rem 0;"><strong>Max Pages / Domain:</strong> {pub["crawl_max_pages_per_domain"]}</p>
                <p style="color:#e2e8f0;margin:0.4rem 0;"><strong>Request Timeout / Delay:</strong> {pub["crawl_timeout_seconds"]}s / {pub["crawl_delay_seconds"]}s</p>
                <p style="color:#e2e8f0;margin:0.4rem 0;"><strong>robots.txt Etiquette:</strong> {"Enforced ✅" if pub["crawl_respect_robots"] else "Disabled"}</p>
                <p style="color:#e2e8f0;margin:0.4rem 0;"><strong>SSRF Protection:</strong> Strict private/localhost/IP blocking ✅</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.write("")
    st.markdown(
        f"""
        <div class="panel">
            <div class="section-kicker">Environment Setup Guide</div>
            <p style="color:#cbd5e1;font-size:0.88rem;margin:0.35rem 0 0.5rem 0;">
                Copy <code>.env.example</code> to <code>.env</code>, set <code>OPENAI_API_KEY</code>, and restart the dashboard or CLI to enable OpenAI LLM extraction.
            </p>
            <p style="color:#94a3b8;font-size:0.82rem;margin:0;">
                FastAPI REST backend: <code>python main.py --serve-api</code> (interactive Swagger docs at <code>{_esc(pub['api_base_url'])}/docs</code>).
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.code("copy .env.example .env\n# Set OPENAI_API_KEY=sk-...\nstreamlit run app.py", language="bash")
