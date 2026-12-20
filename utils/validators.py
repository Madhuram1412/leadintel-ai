"""Domain validation, URL normalization, and strict SSRF protection."""

from __future__ import annotations

import ipaddress
import re
import socket
from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple
from urllib.parse import urlparse, urlunparse

# Strict hostname label pattern (RFC 1035 / 1123 subset, supports IDN punycode)
_DOMAIN_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")

_BLOCKED_HOSTNAMES = {
    "localhost",
    "localhost.localdomain",
    "ip6-localhost",
    "ip6-loopback",
    "metadata.google.internal",
    "metadata.goog",
    "metadata",
    "instance-data",
}

_BLOCKED_SUFFIXES = (
    ".localhost",
    ".local",
    ".internal",
    ".home.arpa",
    ".localdomain",
)


@dataclass(frozen=True)
class ValidationResult:
    """Outcome of validating a user-supplied domain or URL."""

    is_valid: bool
    normalized_domain: Optional[str] = None
    canonical_url: Optional[str] = None
    error: Optional[str] = None


def _is_forbidden_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Return True if IP address is non-public or unsafe to crawl."""
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        ip_obj = ip_obj.ipv4_mapped
    return (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
        or not ip_obj.is_global
    )


def _check_literal_ip(hostname: str) -> Optional[str]:
    """Reject raw IP literals that are private/internal/loopback."""
    stripped = hostname.strip("[]")
    try:
        ip_obj = ipaddress.ip_address(stripped)
    except ValueError:
        return None
    if _is_forbidden_ip(ip_obj):
        return f"Blocked private/reserved IP address: {stripped}"
    return "Direct IP addresses are not permitted; please provide a public domain name."


def check_dns_ssrf(hostname: str) -> Tuple[bool, Optional[str]]:
    """Resolve hostname via DNS and verify all resolved IPs are globally routable."""
    try:
        infos = socket.getaddrinfo(hostname, None, proto=socket.IPPROTO_TCP)
    except socket.gaierror as exc:
        return False, f"DNS resolution failed for '{hostname}': {exc}"
    except Exception as exc:
        return False, f"Network lookup error for '{hostname}': {exc}"

    if not infos:
        return False, f"No DNS records found for '{hostname}'."

    for info in infos:
        addr = info[4][0]
        try:
            ip_obj = ipaddress.ip_address(addr)
        except ValueError:
            continue
        if _is_forbidden_ip(ip_obj):
            return False, f"SSRF protection blocked '{hostname}' (resolves to non-public IP {addr})."
    return True, None


def validate_domain(raw_input: str, verify_dns: bool = False) -> ValidationResult:
    """Validate and normalize a user-provided domain or URL."""
    if raw_input is None or not str(raw_input).strip():
        return ValidationResult(is_valid=False, error="Domain cannot be empty.")

    cleaned = str(raw_input).strip()
    if any(ch.isspace() for ch in cleaned):
        return ValidationResult(is_valid=False, error=f"Invalid whitespace in domain: '{cleaned}'.")

    # Add scheme if omitted so urlparse handles hostname reliably
    has_scheme = "://" in cleaned
    candidate = cleaned if has_scheme else f"https://{cleaned}"
    parsed = urlparse(candidate)

    if parsed.scheme.lower() not in {"http", "https"}:
        return ValidationResult(
            is_valid=False,
            error=f"Unsupported URL scheme '{parsed.scheme}'. Only http and https are allowed.",
        )

    if parsed.username or parsed.password:
        return ValidationResult(is_valid=False, error="Credentials inside URLs are not permitted.")

    if parsed.port is not None and parsed.port not in {80, 443}:
        return ValidationResult(
            is_valid=False,
            error=f"Non-standard port {parsed.port} is blocked for security reasons.",
        )

    hostname = (parsed.hostname or "").lower().rstrip(".")
    if not hostname:
        return ValidationResult(is_valid=False, error=f"Could not extract hostname from '{cleaned}'.")

    # Check blocked local/internal hostnames
    if hostname in _BLOCKED_HOSTNAMES or hostname.endswith(_BLOCKED_SUFFIXES):
        return ValidationResult(
            is_valid=False,
            error=f"Blocked local/internal hostname: '{hostname}'.",
        )

    # Check raw IP literals (and decimal/hex IPv4 tricks like 2130706433 or 0x7f000001)
    ip_err = _check_literal_ip(hostname)
    if ip_err:
        return ValidationResult(is_valid=False, error=ip_err)

    if hostname.startswith("0x") or hostname.isdigit():
        return ValidationResult(is_valid=False, error=f"Invalid or obfuscated IP hostname: '{hostname}'.")

    # Must contain at least one dot and valid TLD
    labels = hostname.split(".")
    if len(labels) < 2:
        return ValidationResult(
            is_valid=False,
            error=f"'{hostname}' is not a valid public domain name (missing TLD).",
        )
    if len(hostname) > 253:
        return ValidationResult(is_valid=False, error="Domain name exceeds 253 characters.")

    for label in labels:
        if not _DOMAIN_LABEL_RE.match(label):
            return ValidationResult(
                is_valid=False,
                error=f"Invalid domain label '{label}' in '{hostname}'.",
            )

    tld = labels[-1]
    if tld.isdigit() or len(tld) < 2:
        return ValidationResult(is_valid=False, error=f"Invalid top-level domain '.{tld}'.")

    # Optional DNS SSRF verification
    if verify_dns:
        ok, err = check_dns_ssrf(hostname)
        if not ok:
            return ValidationResult(is_valid=False, error=err)

    # Strip leading www. for canonical domain identity
    normalized = hostname[4:] if hostname.startswith("www.") and len(labels) >= 3 else hostname
    canonical_url = f"https://{normalized}"
    return ValidationResult(
        is_valid=True,
        normalized_domain=normalized,
        canonical_url=canonical_url,
    )


def validate_url_for_crawl(url: str, allowed_domain: str, verify_dns: bool = False) -> bool:
    """Ensure a discovered link is safe, http(s), and belongs to the target company domain."""
    try:
        parsed = urlparse(url)
    except Exception:
        return False

    if parsed.scheme.lower() not in {"http", "https"}:
        return False
    if parsed.username or parsed.password:
        return False
    if parsed.port is not None and parsed.port not in {80, 443}:
        return False

    hostname = (parsed.hostname or "").lower().rstrip(".")
    if not hostname:
        return False
    if hostname in _BLOCKED_HOSTNAMES or hostname.endswith(_BLOCKED_SUFFIXES):
        return False
    if _check_literal_ip(hostname):
        return False

    base = allowed_domain.lower().removeprefix("www.").rstrip(".")
    clean_host = hostname.removeprefix("www.")
    if clean_host != base and not clean_host.endswith(f".{base}"):
        return False

    if verify_dns:
        ok, _ = check_dns_ssrf(hostname)
        if not ok:
            return False
    return True


def normalize_url(url: str) -> str:
    """Normalize a URL for deduplication (strip fragment, trailing slash, tracking params)."""
    parsed = urlparse(url.strip())
    scheme = parsed.scheme.lower() or "https"
    netloc = parsed.netloc.lower()
    if netloc.endswith(":80") and scheme == "http":
        netloc = netloc[:-3]
    elif netloc.endswith(":443") and scheme == "https":
        netloc = netloc[:-4]
    path = re.sub(r"/{2,}", "/", parsed.path or "/")
    if path != "/" and path.endswith("/"):
        path = path[:-1]
    return urlunparse((scheme, netloc, path, "", "", ""))


def parse_domain_batch(raw_domains: Iterable[str]) -> List[str]:
    """Split comma/newline/semicolon-separated domain inputs and deduplicate preserving order."""
    seen = set()
    result: List[str] = []
    for item in raw_domains:
        parts = re.split(r"[\s,;]+", str(item or "").strip())
        for part in parts:
            if not part:
                continue
            key = part.lower().strip()
            if key not in seen:
                seen.add(key)
                result.append(part.strip())
    return result
