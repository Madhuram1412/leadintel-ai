"""FastAPI REST API backend for LeadIntel AI."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel, Field

from agent.workflow import LeadIntelWorkflow
from backend.database import Database
from utils.config import get_settings
from utils.exporters import records_to_csv_string, records_to_json_string
from utils.validators import validate_domain

app = FastAPI(
    title="LeadIntel AI API",
    description="Autonomous Company Intelligence & Lead Enrichment Agent REST API",
    version="1.0.0",
)

# Restrict CORS to local dashboard origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8501",
        "http://127.0.0.1:8501",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["*"],
)


class ExtractRequest(BaseModel):
    """Request payload for launching an autonomous extraction run."""

    domains: List[str] = Field(..., min_length=1, max_length=25)
    use_playwright: Optional[bool] = None
    max_pages: Optional[int] = Field(default=None, ge=1, le=12)
    prefer_llm: bool = True
    verify_dns: bool = True


class ValidateRequest(BaseModel):
    """Request payload for domain validation."""

    domains: List[str] = Field(..., min_length=1, max_length=50)
    verify_dns: bool = False


def _get_db() -> Database:
    settings = get_settings()
    db = Database(settings.database_path)
    db.seed_from_json_if_empty(settings.output_json_path)
    return db


@app.get("/api/health")
def health_check() -> Dict[str, Any]:
    """Return service health and non-sensitive configuration status."""
    settings = get_settings()
    return {
        "status": "ok",
        "service": "LeadIntel AI",
        "version": "1.0.0",
        "openai_configured": settings.has_openai_key,
        "model": settings.openai_model if settings.has_openai_key else "extractive_fallback",
    }


@app.get("/api/settings")
def public_settings() -> Dict[str, Any]:
    """Return safe, masked runtime settings (API keys are never exposed)."""
    return get_settings().public_summary()


@app.post("/api/validate")
def validate_domains_endpoint(payload: ValidateRequest) -> Dict[str, Any]:
    """Validate and SSRF-check a batch of user-submitted domains."""
    results = []
    for raw in payload.domains:
        res = validate_domain(raw, verify_dns=payload.verify_dns)
        results.append(
            {
                "input": raw,
                "is_valid": res.is_valid,
                "normalized_domain": res.normalized_domain,
                "canonical_url": res.canonical_url,
                "error": res.error,
            }
        )
    return {"results": results}


@app.post("/api/extract")
def run_extraction(payload: ExtractRequest) -> Dict[str, Any]:
    """Execute the autonomous 12-step LeadIntel AI extraction pipeline."""
    settings = get_settings()
    workflow = LeadIntelWorkflow(settings=settings)
    result = workflow.run(
        domains=payload.domains,
        use_playwright=payload.use_playwright,
        max_pages=payload.max_pages,
        prefer_llm=payload.prefer_llm,
        verify_dns=payload.verify_dns,
        persist_db=True,
        export_files=True,
    )
    return result.model_dump(mode="json")


@app.get("/api/runs")
def list_runs(limit: int = Query(default=50, ge=1, le=200)) -> Dict[str, Any]:
    db = _get_db()
    return {"runs": db.list_runs(limit=limit)}


@app.get("/api/runs/{run_id}")
def get_run_detail(run_id: str) -> Dict[str, Any]:
    db = _get_db()
    runs = [r for r in db.list_runs(limit=200) if r["run_id"] == run_id]
    if not runs:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
    companies = db.get_companies_for_run(run_id)
    return {
        "run": runs[0],
        "companies": [c.model_dump(mode="json") for c in companies],
    }


@app.delete("/api/runs/{run_id}")
def delete_run(run_id: str) -> Dict[str, Any]:
    db = _get_db()
    deleted = db.delete_run(run_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
    return {"deleted": True, "run_id": run_id}


@app.get("/api/companies")
def list_companies(latest_only: bool = True) -> Dict[str, Any]:
    db = _get_db()
    companies = db.get_latest_companies() if latest_only else db.get_all_companies()
    return {
        "count": len(companies),
        "companies": [c.model_dump(mode="json") for c in companies],
    }


@app.get("/api/companies/{domain}")
def get_company(domain: str) -> Dict[str, Any]:
    db = _get_db()
    target = domain.strip().lower().removeprefix("www.")
    companies = db.get_latest_companies()
    match = next((c for c in companies if c.domain.lower() == target), None)
    if not match:
        raise HTTPException(status_code=404, detail=f"Company '{domain}' not found.")
    return match.model_dump(mode="json")


@app.get("/api/leadership")
def list_leadership() -> Dict[str, Any]:
    db = _get_db()
    directory = db.get_leadership_directory()
    return {"count": len(directory), "leadership": directory}


@app.get("/api/analytics")
def get_analytics() -> Dict[str, Any]:
    db = _get_db()
    return db.get_analytics_summary()


@app.get("/api/export/json")
def export_json_endpoint() -> Response:
    db = _get_db()
    companies = db.get_latest_companies()
    content = records_to_json_string(companies, metadata={"source": "LeadIntel AI API"})
    return Response(
        content=content,
        media_type="application/json",
        headers={"Content-Disposition": 'attachment; filename="leadintel_output.json"'},
    )


@app.get("/api/export/csv")
def export_csv_endpoint() -> Response:
    db = _get_db()
    companies = db.get_latest_companies()
    content = records_to_csv_string(companies)
    return Response(
        content=content,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="leadintel_output.csv"'},
    )
