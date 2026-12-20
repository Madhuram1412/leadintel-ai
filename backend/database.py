"""SQLite persistence layer for LeadIntel AI runs, companies, leadership, sources, and analytics."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence

from agent.schemas import (
    CompanyIntelligence,
    ConfidenceBreakdown,
    ExtractionRunSummary,
    LeadershipMember,
    SourceReference,
    TokenUsage,
)


class Database:
    """Thread-safe lightweight SQLite repository for LeadIntel AI."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    started_at TEXT NOT NULL,
                    completed_at TEXT,
                    domains_json TEXT NOT NULL,
                    total_domains INTEGER DEFAULT 0,
                    succeeded INTEGER DEFAULT 0,
                    partial INTEGER DEFAULT 0,
                    blocked INTEGER DEFAULT 0,
                    failed INTEGER DEFAULT 0,
                    extraction_mode TEXT,
                    model_used TEXT,
                    total_prompt_tokens INTEGER DEFAULT 0,
                    total_completion_tokens INTEGER DEFAULT 0,
                    total_tokens INTEGER DEFAULT 0,
                    total_cost_usd REAL DEFAULT 0.0,
                    duration_seconds REAL DEFAULT 0.0,
                    output_json_path TEXT,
                    output_csv_path TEXT
                );

                CREATE TABLE IF NOT EXISTS companies (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    domain TEXT NOT NULL,
                    website_url TEXT,
                    status TEXT NOT NULL,
                    extraction_mode TEXT,
                    company_name TEXT,
                    industry TEXT,
                    company_overview TEXT,
                    products_json TEXT,
                    audience_json TEXT,
                    ideal_customer_profile TEXT,
                    emails_json TEXT,
                    linkedin_json TEXT,
                    confidence_score REAL DEFAULT 0.0,
                    confidence_breakdown_json TEXT,
                    data_gaps_json TEXT,
                    discovered_pages_count INTEGER DEFAULT 0,
                    pages_crawled_count INTEGER DEFAULT 0,
                    robots_status TEXT,
                    bot_blocked INTEGER DEFAULT 0,
                    warnings_json TEXT,
                    error_message TEXT,
                    model TEXT,
                    prompt_tokens INTEGER DEFAULT 0,
                    completion_tokens INTEGER DEFAULT 0,
                    total_tokens INTEGER DEFAULT 0,
                    raw_tokens_before_cleaning INTEGER DEFAULT 0,
                    tokens_after_cleaning INTEGER DEFAULT 0,
                    estimated_cost_usd REAL DEFAULT 0.0,
                    duration_seconds REAL DEFAULT 0.0,
                    extracted_at TEXT NOT NULL,
                    FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS leadership (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    company_id INTEGER NOT NULL,
                    run_id TEXT NOT NULL,
                    domain TEXT NOT NULL,
                    company_name TEXT,
                    name TEXT NOT NULL,
                    title TEXT,
                    linkedin_url TEXT,
                    source_url TEXT,
                    FOREIGN KEY (company_id) REFERENCES companies(id) ON DELETE CASCADE,
                    FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS source_pages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    company_id INTEGER NOT NULL,
                    run_id TEXT NOT NULL,
                    domain TEXT NOT NULL,
                    url TEXT NOT NULL,
                    page_type TEXT,
                    title TEXT,
                    http_status INTEGER DEFAULT 0,
                    render_engine TEXT,
                    char_count INTEGER DEFAULT 0,
                    tokens_estimate INTEGER DEFAULT 0,
                    FOREIGN KEY (company_id) REFERENCES companies(id) ON DELETE CASCADE,
                    FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_companies_domain ON companies(domain);
                CREATE INDEX IF NOT EXISTS idx_companies_run_id ON companies(run_id);
                CREATE INDEX IF NOT EXISTS idx_leadership_domain ON leadership(domain);
                CREATE INDEX IF NOT EXISTS idx_sources_company_id ON source_pages(company_id);
                """
            )

    def save_run(self, summary: ExtractionRunSummary, companies: Sequence[CompanyIntelligence]) -> None:
        """Persist an entire extraction run and all associated records atomically."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO runs (
                    run_id, started_at, completed_at, domains_json, total_domains,
                    succeeded, partial, blocked, failed, extraction_mode, model_used,
                    total_prompt_tokens, total_completion_tokens, total_tokens,
                    total_cost_usd, duration_seconds, output_json_path, output_csv_path
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    summary.run_id,
                    summary.started_at,
                    summary.completed_at,
                    json.dumps(summary.domains_requested),
                    summary.total_domains,
                    summary.succeeded,
                    summary.partial,
                    summary.blocked,
                    summary.failed,
                    summary.extraction_mode,
                    summary.model_used,
                    summary.total_prompt_tokens,
                    summary.total_completion_tokens,
                    summary.total_tokens,
                    summary.total_cost_usd,
                    summary.duration_seconds,
                    summary.output_json_path,
                    summary.output_csv_path,
                ),
            )

            for c in companies:
                cur = conn.execute(
                    """
                    INSERT INTO companies (
                        run_id, domain, website_url, status, extraction_mode,
                        company_name, industry, company_overview, products_json,
                        audience_json, ideal_customer_profile, emails_json,
                        linkedin_json, confidence_score, confidence_breakdown_json,
                        data_gaps_json, discovered_pages_count, pages_crawled_count,
                        robots_status, bot_blocked, warnings_json, error_message,
                        model, prompt_tokens, completion_tokens, total_tokens,
                        raw_tokens_before_cleaning, tokens_after_cleaning,
                        estimated_cost_usd, duration_seconds, extracted_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        summary.run_id,
                        c.domain,
                        c.website_url,
                        c.status,
                        c.extraction_mode,
                        c.company_name,
                        c.industry,
                        c.company_overview,
                        json.dumps(c.products_and_services),
                        json.dumps(c.target_audience),
                        c.ideal_customer_profile,
                        json.dumps(c.public_emails),
                        json.dumps(c.linkedin_urls),
                        c.confidence_score,
                        json.dumps(c.confidence_breakdown.model_dump(mode="json")),
                        json.dumps(c.data_gaps),
                        c.discovered_pages_count,
                        c.pages_crawled_count,
                        c.robots_status,
                        1 if c.bot_blocked else 0,
                        json.dumps(c.warnings),
                        c.error_message,
                        c.token_usage.model,
                        c.token_usage.prompt_tokens,
                        c.token_usage.completion_tokens,
                        c.token_usage.total_tokens,
                        c.token_usage.raw_tokens_before_cleaning,
                        c.token_usage.tokens_after_cleaning,
                        c.token_usage.estimated_cost_usd,
                        c.duration_seconds,
                        c.extracted_at,
                    ),
                )
                company_id = int(cur.lastrowid)

                for member in c.leadership:
                    conn.execute(
                        """
                        INSERT INTO leadership (
                            company_id, run_id, domain, company_name, name, title, linkedin_url, source_url
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            company_id,
                            summary.run_id,
                            c.domain,
                            c.company_name or c.domain,
                            member.name,
                            member.title,
                            member.linkedin_url,
                            member.source_url,
                        ),
                    )

                for src in c.source_references:
                    conn.execute(
                        """
                        INSERT INTO source_pages (
                            company_id, run_id, domain, url, page_type, title,
                            http_status, render_engine, char_count, tokens_estimate
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            company_id,
                            summary.run_id,
                            c.domain,
                            src.url,
                            src.page_type,
                            src.title,
                            src.http_status,
                            src.render_engine,
                            src.char_count,
                            src.tokens_estimate,
                        ),
                    )

    def _hydrate_company(self, conn: sqlite3.Connection, row: sqlite3.Row) -> CompanyIntelligence:
        cid = int(row["id"])
        lead_rows = conn.execute(
            "SELECT name, title, linkedin_url, source_url FROM leadership WHERE company_id = ?",
            (cid,),
        ).fetchall()
        src_rows = conn.execute(
            """
            SELECT url, page_type, title, http_status, render_engine, char_count, tokens_estimate
            FROM source_pages WHERE company_id = ?
            """,
            (cid,),
        ).fetchall()

        breakdown_raw = json.loads(row["confidence_breakdown_json"] or "{}")
        return CompanyIntelligence(
            domain=row["domain"],
            website_url=row["website_url"] or "",
            status=row["status"],
            extraction_mode=row["extraction_mode"] or "none",
            company_name=row["company_name"],
            industry=row["industry"],
            company_overview=row["company_overview"],
            products_and_services=json.loads(row["products_json"] or "[]"),
            target_audience=json.loads(row["audience_json"] or "[]"),
            ideal_customer_profile=row["ideal_customer_profile"],
            public_emails=json.loads(row["emails_json"] or "[]"),
            linkedin_urls=json.loads(row["linkedin_json"] or "[]"),
            leadership=[LeadershipMember(**dict(lr)) for lr in lead_rows],
            confidence_score=float(row["confidence_score"] or 0.0),
            confidence_breakdown=ConfidenceBreakdown(**breakdown_raw) if breakdown_raw else ConfidenceBreakdown(),
            data_gaps=json.loads(row["data_gaps_json"] or "[]"),
            source_references=[SourceReference(**dict(sr)) for sr in src_rows],
            discovered_pages_count=int(row["discovered_pages_count"] or 0),
            pages_crawled_count=int(row["pages_crawled_count"] or 0),
            robots_status=row["robots_status"] or "not_checked",
            bot_blocked=bool(row["bot_blocked"]),
            warnings=json.loads(row["warnings_json"] or "[]"),
            error_message=row["error_message"],
            token_usage=TokenUsage(
                model=row["model"] or "none",
                prompt_tokens=int(row["prompt_tokens"] or 0),
                completion_tokens=int(row["completion_tokens"] or 0),
                total_tokens=int(row["total_tokens"] or 0),
                raw_tokens_before_cleaning=int(row["raw_tokens_before_cleaning"] or 0),
                tokens_after_cleaning=int(row["tokens_after_cleaning"] or 0),
                estimated_cost_usd=float(row["estimated_cost_usd"] or 0.0),
            ),
            duration_seconds=float(row["duration_seconds"] or 0.0),
            extracted_at=row["extracted_at"],
        )

    def list_runs(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Return extraction run history newest-first."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM runs ORDER BY started_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        results: List[Dict[str, Any]] = []
        for row in rows:
            d = dict(row)
            d["domains_requested"] = json.loads(d.pop("domains_json") or "[]")
            results.append(d)
        return results

    def get_companies_for_run(self, run_id: str) -> List[CompanyIntelligence]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM companies WHERE run_id = ? ORDER BY id ASC",
                (run_id,),
            ).fetchall()
            return [self._hydrate_company(conn, r) for r in rows]

    def get_latest_companies(self) -> List[CompanyIntelligence]:
        """Return the latest intelligence record per unique domain."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT c.* FROM companies c
                INNER JOIN (
                    SELECT domain, MAX(id) AS max_id
                    FROM companies
                    GROUP BY domain
                ) latest ON c.id = latest.max_id
                ORDER BY c.confidence_score DESC, c.domain ASC
                """
            ).fetchall()
            return [self._hydrate_company(conn, r) for r in rows]

    def get_all_companies(self, limit: int = 200) -> List[CompanyIntelligence]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM companies ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [self._hydrate_company(conn, r) for r in rows]

    def get_leadership_directory(self) -> List[Dict[str, Any]]:
        """Return leadership members from the latest extraction of each domain."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT l.domain, l.company_name, l.name, l.title, l.linkedin_url, l.source_url, c.extracted_at
                FROM leadership l
                INNER JOIN (
                    SELECT domain, MAX(id) AS max_id
                    FROM companies
                    GROUP BY domain
                ) latest ON l.company_id = latest.max_id
                INNER JOIN companies c ON c.id = l.company_id
                ORDER BY l.company_name ASC, l.name ASC
                """
            ).fetchall()
        return [dict(r) for r in rows]

    def get_analytics_summary(self) -> Dict[str, Any]:
        """Aggregate metrics for the dashboard Overview and Token & Cost Analytics pages."""
        with self._connect() as conn:
            run_count = int(conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0])
            comp_stats = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_records,
                    COUNT(DISTINCT domain) AS unique_domains,
                    SUM(CASE WHEN status = 'success' THEN 1 ELSE 0 END) AS succeeded,
                    SUM(CASE WHEN status = 'partial' THEN 1 ELSE 0 END) AS partial,
                    SUM(CASE WHEN status = 'blocked' THEN 1 ELSE 0 END) AS blocked,
                    SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END) AS failed,
                    AVG(confidence_score) AS avg_confidence,
                    SUM(pages_crawled_count) AS total_pages_crawled,
                    SUM(prompt_tokens) AS total_prompt_tokens,
                    SUM(completion_tokens) AS total_completion_tokens,
                    SUM(total_tokens) AS total_tokens,
                    SUM(raw_tokens_before_cleaning) AS total_raw_tokens,
                    SUM(tokens_after_cleaning) AS total_clean_tokens,
                    SUM(estimated_cost_usd) AS total_cost_usd
                FROM companies
                """
            ).fetchone()
            model_rows = conn.execute(
                """
                SELECT
                    model,
                    COUNT(*) AS extractions,
                    SUM(prompt_tokens) AS prompt_tokens,
                    SUM(completion_tokens) AS completion_tokens,
                    SUM(total_tokens) AS total_tokens,
                    SUM(estimated_cost_usd) AS cost_usd
                FROM companies
                GROUP BY model
                """
            ).fetchall()
            total_leadership = int(
                conn.execute(
                    """
                    SELECT COUNT(*) FROM leadership l
                    INNER JOIN (SELECT domain, MAX(id) AS max_id FROM companies GROUP BY domain) latest
                    ON l.company_id = latest.max_id
                    """
                ).fetchone()[0]
            )

        raw_tok = int(comp_stats["total_raw_tokens"] or 0)
        clean_tok = int(comp_stats["total_clean_tokens"] or 0)
        savings_pct = round(((raw_tok - clean_tok) / raw_tok) * 100.0, 1) if raw_tok > 0 and raw_tok >= clean_tok else 0.0

        return {
            "total_runs": run_count,
            "total_records": int(comp_stats["total_records"] or 0),
            "unique_domains": int(comp_stats["unique_domains"] or 0),
            "succeeded": int(comp_stats["succeeded"] or 0),
            "partial": int(comp_stats["partial"] or 0),
            "blocked": int(comp_stats["blocked"] or 0),
            "failed": int(comp_stats["failed"] or 0),
            "avg_confidence": round(float(comp_stats["avg_confidence"] or 0.0), 3),
            "total_pages_crawled": int(comp_stats["total_pages_crawled"] or 0),
            "total_leadership": total_leadership,
            "total_prompt_tokens": int(comp_stats["total_prompt_tokens"] or 0),
            "total_completion_tokens": int(comp_stats["total_completion_tokens"] or 0),
            "total_tokens": int(comp_stats["total_tokens"] or 0),
            "total_raw_tokens": raw_tok,
            "total_clean_tokens": clean_tok,
            "token_savings_pct": savings_pct,
            "total_cost_usd": round(float(comp_stats["total_cost_usd"] or 0.0), 6),
            "by_model": [dict(r) for r in model_rows],
        }

    def delete_run(self, run_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM runs WHERE run_id = ?", (run_id,))
            return cur.rowcount > 0

    def seed_from_json_if_empty(self, json_path: Path) -> bool:
        """Import initial results from output.json if the database has no runs yet."""
        if not json_path.exists():
            return False
        if self.list_runs(limit=1):
            return False
        try:
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            raw_companies = payload.get("companies") or []
            if not raw_companies:
                return False
            companies = [CompanyIntelligence.model_validate(item) for item in raw_companies]
            meta = payload.get("metadata") or {}
            summary = ExtractionRunSummary(
                run_id=str(meta.get("run_id") or "seed_initial_run"),
                started_at=str(meta.get("started_at") or payload.get("generated_at") or ""),
                completed_at=meta.get("completed_at") or payload.get("generated_at"),
                domains_requested=[c.domain for c in companies],
                total_domains=len(companies),
                succeeded=sum(1 for c in companies if c.status == "success"),
                partial=sum(1 for c in companies if c.status == "partial"),
                blocked=sum(1 for c in companies if c.status == "blocked"),
                failed=sum(1 for c in companies if c.status == "failed"),
                extraction_mode=str(meta.get("extraction_mode") or "extractive_fallback"),
                model_used=str(meta.get("model_used") or "extractive_fallback"),
                total_prompt_tokens=sum(c.token_usage.prompt_tokens for c in companies),
                total_completion_tokens=sum(c.token_usage.completion_tokens for c in companies),
                total_tokens=sum(c.token_usage.total_tokens for c in companies),
                total_cost_usd=round(sum(c.token_usage.estimated_cost_usd for c in companies), 6),
                duration_seconds=float(meta.get("duration_seconds") or 0.0),
                output_json_path=str(json_path),
            )
            self.save_run(summary, companies)
            return True
        except Exception:
            return False
