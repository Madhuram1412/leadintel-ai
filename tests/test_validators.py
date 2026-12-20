"""Tests for domain validation, normalization, and SSRF protection."""

from utils.validators import (
    normalize_url,
    parse_domain_batch,
    validate_domain,
    validate_url_for_crawl,
)


def test_valid_public_domains():
    for raw in ("postman.com", "https://www.supabase.com/", "http://vapi.ai/about"):
        res = validate_domain(raw, verify_dns=False)
        assert res.is_valid, f"Expected valid for {raw}: {res.error}"
        assert res.normalized_domain is not None
        assert res.canonical_url == f"https://{res.normalized_domain}"


def test_www_normalization():
    res = validate_domain("https://www.postman.com/pricing", verify_dns=False)
    assert res.is_valid
    assert res.normalized_domain == "postman.com"
    # Domains starting with 'w' must NOT have their leading 'w' stripped!
    for w_domain in ("webflow.com", "wise.com", "wix.com", "www.webflow.com"):
        w_res = validate_domain(w_domain, verify_dns=False)
        assert w_res.is_valid
        expected = w_domain.removeprefix("www.")
        assert w_res.normalized_domain == expected
        assert validate_url_for_crawl(f"https://{expected}/about", expected)
        assert validate_url_for_crawl(f"https://www.{expected}/pricing", expected)


def test_blocks_localhost_and_private_ips():
    blocked = [
        "localhost",
        "http://localhost:8000",
        "sub.localhost",
        "127.0.0.1",
        "10.0.0.1",
        "172.16.5.10",
        "192.168.1.1",
        "169.254.169.254",
        "[::1]",
        "metadata.google.internal",
        "internal.home.arpa",
        "2130706433",
        "0x7f000001",
    ]
    for target in blocked:
        res = validate_domain(target, verify_dns=False)
        assert not res.is_valid, f"Expected SSRF block for {target}"


def test_blocks_bad_schemes_credentials_and_ports():
    for target in (
        "file:///etc/passwd",
        "ftp://postman.com",
        "https://user:pass@postman.com",
        "https://postman.com:8443",
        "not a domain",
        "",
        "intranet",
    ):
        res = validate_domain(target, verify_dns=False)
        assert not res.is_valid, f"Expected invalid for {target}"


def test_validate_url_for_crawl_boundaries():
    assert validate_url_for_crawl("https://postman.com/about", "postman.com")
    assert validate_url_for_crawl("https://www.postman.com/pricing", "postman.com")
    assert not validate_url_for_crawl("https://evil.com/about", "postman.com")
    assert not validate_url_for_crawl("javascript:alert(1)", "postman.com")
    assert not validate_url_for_crawl("http://127.0.0.1/admin", "postman.com")


def test_normalize_url_and_batch_parse():
    assert normalize_url("https://postman.com/about/?utm_source=x#top") == "https://postman.com/about"
    assert normalize_url("https://postman.com/") == "https://postman.com/"
    batch = parse_domain_batch(["postman.com, supabase.com\nvapi.ai; postman.com"])
    assert batch == ["postman.com", "supabase.com", "vapi.ai"]
