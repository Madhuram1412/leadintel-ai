"""JSON and CSV export utilities for extracted company intelligence."""

from __future__ import annotations

import csv
import io
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

from agent.schemas import CompanyIntelligence

CSV_COLUMNS = [
    "domain",
    "company_name",
    "industry",
    "status",
    "confidence_score",
    "extraction_mode",
    "website_url",
    "company_overview",
    "products_and_services",
    "target_audience",
    "ideal_customer_profile",
    "public_emails",
    "linkedin_urls",
    "leadership",
    "pages_crawled_count",
    "source_urls",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "estimated_cost_usd",
    "error_message",
    "extracted_at",
]


def _normalize_record(item: CompanyIntelligence | Dict[str, Any]) -> Dict[str, Any]:
    if isinstance(item, CompanyIntelligence):
        return item.model_dump(mode="json")
    return dict(item)


def _format_list(values: Any) -> str:
    if not values:
        return "Not publicly available"
    if isinstance(values, str):
        return values.strip() or "Not publicly available"
    cleaned = [str(v).strip() for v in values if str(v).strip()]
    return "; ".join(cleaned) if cleaned else "Not publicly available"


def _format_leadership(leadership: Any) -> str:
    if not leadership:
        return "Not publicly available"
    parts: List[str] = []
    for member in leadership:
        if isinstance(member, dict):
            name = str(member.get("name", "")).strip()
            title = str(member.get("title", "")).strip()
            li = str(member.get("linkedin_url") or "").strip()
            if name:
                entry = f"{name} ({title})" if title else name
                if li:
                    entry += f" [{li}]"
                parts.append(entry)
        else:
            parts.append(str(member))
    return "; ".join(parts) if parts else "Not publicly available"


def record_to_csv_row(item: CompanyIntelligence | Dict[str, Any]) -> Dict[str, Any]:
    """Flatten a single CompanyIntelligence record into a CSV row dictionary."""
    data = _normalize_record(item)
    usage = data.get("token_usage") or {}
    sources = data.get("source_references") or []
    source_urls = [s.get("url", "") if isinstance(s, dict) else str(s) for s in sources]

    return {
        "domain": data.get("domain", ""),
        "company_name": data.get("company_name") or "Not identified",
        "industry": data.get("industry") or "Not identified",
        "status": data.get("status", "unknown"),
        "confidence_score": data.get("confidence_score", 0.0),
        "extraction_mode": data.get("extraction_mode", ""),
        "website_url": data.get("website_url", ""),
        "company_overview": data.get("company_overview") or "Not publicly available",
        "products_and_services": _format_list(data.get("products_and_services")),
        "target_audience": _format_list(data.get("target_audience")),
        "ideal_customer_profile": data.get("ideal_customer_profile") or "Not identified",
        "public_emails": _format_list(data.get("public_emails")),
        "linkedin_urls": _format_list(data.get("linkedin_urls")),
        "leadership": _format_leadership(data.get("leadership")),
        "pages_crawled_count": len(source_urls),
        "source_urls": _format_list(source_urls),
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
        "total_tokens": usage.get("total_tokens", 0),
        "estimated_cost_usd": usage.get("estimated_cost_usd", 0.0),
        "error_message": data.get("error_message") or "",
        "extracted_at": data.get("extracted_at", ""),
    }


def records_to_json_string(
    records: Sequence[CompanyIntelligence | Dict[str, Any]],
    metadata: Dict[str, Any] | None = None,
) -> str:
    """Serialize company intelligence records into pretty JSON."""
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "application": "LeadIntel AI",
        "total_companies": len(records),
        "metadata": metadata or {},
        "companies": [_normalize_record(r) for r in records],
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)


def records_to_csv_string(records: Iterable[CompanyIntelligence | Dict[str, Any]]) -> str:
    """Serialize company intelligence records into a flat CSV string."""
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=CSV_COLUMNS, extrasaction="ignore")
    writer.writeheader()
    for record in records:
        writer.writerow(record_to_csv_row(record))
    return buffer.getvalue()


def export_json(
    records: Sequence[CompanyIntelligence | Dict[str, Any]],
    output_path: Path,
    metadata: Dict[str, Any] | None = None,
) -> Path:
    """Write structured JSON report to disk."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(records_to_json_string(records, metadata=metadata), encoding="utf-8")
    return output_path


def export_csv(
    records: Sequence[CompanyIntelligence | Dict[str, Any]],
    output_path: Path,
) -> Path:
    """Write flattened CSV report to disk."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(records_to_csv_string(records), encoding="utf-8")
    return output_path
