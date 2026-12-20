"""Tests for HTML cleaning, entity pre-extraction, discovery, and token optimization."""

from agent.cleaner import (
    build_llm_context_bundle,
    clean_html_to_page,
    discover_internal_links,
    is_valid_public_email,
    normalize_linkedin_url,
)

SAMPLE_HTML = """
<!DOCTYPE html>
<html>
<head>
  <title>Acme Labs | Developer API Platform</title>
  <meta name="description" content="Acme Labs builds collaborative API tooling for engineering teams." />
  <script type="application/ld+json">
  {
    "@context": "https://schema.org",
    "@type": "Organization",
    "name": "Acme Labs",
    "description": "Acme Labs provides modern API development infrastructure.",
    "sameAs": ["https://www.linkedin.com/company/acme-labs/?trk=footer"]
  }
  </script>
  <style>.hidden { color: red; }</style>
</head>
<body>
  <div class="cookie-banner">Accept all cookies right now!</div>
  <nav>
    <a href="/about">About Us</a>
    <a href="/pricing">Pricing</a>
    <a href="/team">Team</a>
    <a href="/blog/hello">Blog</a>
    <a href="https://external.example.org/other">External</a>
  </nav>
  <main>
    <h1>Build APIs Faster</h1>
    <p>Acme Labs helps engineering teams design, test, and monitor production APIs at scale.</p>
    <h2>API Studio</h2>
    <ul>
      <li>Automated contract testing for REST and GraphQL</li>
      <li>Real-time team workspaces and version control</li>
    </ul>
    <svg><path d="M0 0 L10 10"/></svg>
    <script>console.log("ignore me completely");</script>
  </main>
  <footer>
    <a href="mailto:hello@acmelabs.io">Email us</a>
    <a href="mailto:noreply@acmelabs.io">NoReply</a>
    <a href="https://linkedin.com/company/acme-labs">LinkedIn</a>
    <span>logo@2x.png</span>
  </footer>
</body>
</html>
"""


def test_clean_html_strips_noise_and_keeps_verified_entities():
    page = clean_html_to_page("https://acmelabs.io", SAMPLE_HTML, page_type="home")
    assert "console.log" not in page.clean_markdown
    assert "Accept all cookies" not in page.clean_markdown
    assert "<svg" not in page.clean_markdown
    assert "Build APIs Faster" in page.clean_markdown
    assert "hello@acmelabs.io" in page.extracted_emails
    assert "noreply@acmelabs.io" not in page.extracted_emails
    assert "https://www.linkedin.com/company/acme-labs" in page.extracted_linkedin_urls
    assert page.json_ld_objects[0]["name"] == "Acme Labs"
    assert page.tokens_estimate > 0


def test_email_and_linkedin_filters():
    assert is_valid_public_email("contact@supabase.com")
    assert not is_valid_public_email("noreply@supabase.com")
    assert not is_valid_public_email("icon@2x.png")
    assert not is_valid_public_email("user@example.com")
    assert normalize_linkedin_url("https://linkedin.com/company/postman/?trk=123") == "https://linkedin.com/company/postman"
    assert normalize_linkedin_url("https://linkedin.com/sharing/share-offsite") is None


def test_internal_link_discovery():
    links = discover_internal_links(SAMPLE_HTML, "https://acmelabs.io", "acmelabs.io")
    urls = [u for u, _, _ in links]
    assert "https://acmelabs.io/about" in urls
    assert "https://acmelabs.io/pricing" in urls
    assert "https://acmelabs.io/team" in urls
    # Blog and external links must be excluded
    assert all("/blog/" not in u for u in urls)
    assert all("external.example.org" not in u for u in urls)


def test_subdomain_and_management_slug_not_misclassified():
    html = """
    <html><body>
      <a href="https://docs.acmelabs.io/">Docs</a>
      <a href="https://status.acmelabs.io/">Status</a>
      <a href="https://security.acmelabs.io/">Security</a>
      <a href="https://blog.acmelabs.io/">Blog</a>
      <a href="https://acmelabs.io/solutions/api-lifecycle-management">Lifecycle management</a>
      <a href="https://acmelabs.io/pricing">Pricing</a>
      <a href="https://acmelabs.io/company">Company</a>
    </body></html>
    """
    links = discover_internal_links(html, "https://acmelabs.io", "acmelabs.io")
    types = {u: t for u, t, _ in links}
    assert "https://docs.acmelabs.io/" not in types
    assert "https://status.acmelabs.io/" not in types
    assert "https://security.acmelabs.io/" not in types
    assert "https://blog.acmelabs.io/" not in types
    assert types.get("https://acmelabs.io/solutions/api-lifecycle-management") != "leadership"
    assert types.get("https://acmelabs.io/pricing") == "pricing"
    assert types.get("https://acmelabs.io/company") == "company"


def test_token_budget_bundle():
    p1 = clean_html_to_page("https://acmelabs.io", SAMPLE_HTML, page_type="home")
    p2 = clean_html_to_page("https://acmelabs.io/about", SAMPLE_HTML, page_type="about")
    bundle, raw_tok, clean_tok = build_llm_context_bundle([p1, p2], max_total_tokens=2000)
    assert "SOURCE PAGE (HOME)" in bundle
    assert "https://acmelabs.io/about" in bundle
    assert "PRE-EXTRACTED LINKS" in bundle
    assert clean_tok <= 2200
    assert raw_tok >= 0
