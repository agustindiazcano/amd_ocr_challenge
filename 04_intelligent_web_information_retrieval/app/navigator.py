"""Priority-queue HTTP crawler and link navigator for same-origin retrieval."""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import re
import time
from urllib.parse import urljoin, urlparse, urlunparse

from bs4 import BeautifulSoup
import httpx

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "do",
        "does",
        "for",
        "from",
        "how",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "this",
        "to",
        "was",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
    }
)

_HIGH_VALUE_PATH_TERMS = frozenset(
    {
        "pricing",
        "price",
        "plans",
        "specs",
        "spec",
        "specifications",
        "contact",
        "faq",
        "docs",
        "documentation",
        "about",
        "features",
        "details",
        "product",
        "products",
        "support",
        "api",
        "terms",
        "security",
        "status",
        "team",
        "changelog",
        "release",
        "enterprise",
        "pro",
    }
)

_BINARY_EXTENSIONS = (
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".svg",
    ".ico",
    ".css",
    ".js",
    ".woff",
    ".woff2",
    ".ttf",
    ".eot",
    ".mp4",
    ".mp3",
    ".avi",
    ".mov",
    ".zip",
    ".tar",
    ".gz",
    ".pdf",
)

_ALLOWED_CONTENT_PREFIXES = (
    "text/html",
    "application/xhtml+xml",
    "text/plain",
    "application/json",
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


@dataclass
class CrawledPage:
    """Represents a single fetched page from the target site."""

    url: str
    status_code: int
    html: str
    content_type: str
    depth: int


def _effective_port(parsed) -> int | None:
    if parsed.port is not None:
        return parsed.port
    scheme = (parsed.scheme or "").lower()
    if scheme == "http":
        return 80
    if scheme == "https":
        return 443
    return None


def normalize_url(url: str, base_url: str | None = None) -> str | None:
    """Resolve relative links, strip fragments, and keep HTTP(S) non-binary URLs."""
    if not url:
        return None
    raw = url.strip()
    if not raw:
        return None

    lower_raw = raw.lower()
    if lower_raw.startswith(("mailto:", "javascript:", "tel:", "data:", "#")):
        return None

    resolved = urljoin(base_url, raw) if base_url else raw
    parsed = urlparse(resolved)
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https") or not parsed.hostname:
        return None

    path = parsed.path or "/"
    if path.lower().endswith(_BINARY_EXTENSIONS):
        return None

    # Normalize hostname case and strip fragment; explicitly allow localhost,
    # 127.0.0.1, private Docker network IPs, and internal hostnames.
    host = parsed.hostname.lower()
    if ":" in host:
        host = f"[{host}]"
    netloc = f"{host}:{parsed.port}" if parsed.port is not None else host

    return urlunparse((scheme, netloc, path, parsed.params, parsed.query, ""))


def same_origin(url: str, origin_url: str) -> bool:
    """Return True if url matches origin_url on hostname and effective port."""
    u = urlparse(url)
    o = urlparse(origin_url)
    if not u.hostname or not o.hostname:
        return False
    return (
        u.hostname.lower() == o.hostname.lower()
        and _effective_port(u) == _effective_port(o)
    )


def tokenize_query(text: str) -> set[str]:
    """Extract lowercase alphanumeric tokens, dropping common stopwords when possible."""
    raw_tokens = _TOKEN_RE.findall(text.lower())
    if not raw_tokens:
        return set()
    filtered = {t for t in raw_tokens if t not in _STOPWORDS}
    return filtered if filtered else set(raw_tokens)


def _count_overlap(query_tokens: set[str], candidate_tokens: set[str]) -> float:
    """Count exact token hits plus prefix matches for tokens >= 4 chars."""
    if not query_tokens or not candidate_tokens:
        return 0.0
    score = 0.0
    for qt in query_tokens:
        if qt in candidate_tokens:
            score += 1.0
        elif len(qt) >= 4:
            for ct in candidate_tokens:
                if len(ct) >= 4 and (ct.startswith(qt[:4]) or qt.startswith(ct[:4])):
                    score += 0.5
                    break
    return score


def score_link(
    query_tokens: set[str],
    anchor_text: str,
    url: str,
    surrounding_text: str,
    depth: int,
) -> float:
    """Score candidate link relevance to query_tokens for priority queue ordering."""
    anchor_tokens = set(_TOKEN_RE.findall(anchor_text.lower()))
    parsed = urlparse(url)
    url_tokens = set(_TOKEN_RE.findall(f"{parsed.path} {parsed.query}".lower()))
    surrounding_tokens = set(_TOKEN_RE.findall(surrounding_text[:200].lower()))

    score = (
        3.0 * _count_overlap(query_tokens, anchor_tokens)
        + 2.5 * _count_overlap(query_tokens, url_tokens)
        + 1.0 * _count_overlap(query_tokens, surrounding_tokens)
    )

    if url_tokens & _HIGH_VALUE_PATH_TERMS:
        score += 0.3

    score -= 0.2 * depth
    return score


def _is_supported_content_type(content_type: str) -> bool:
    if not content_type:
        return True
    ctype = content_type.split(";", 1)[0].strip().lower()
    return any(ctype.startswith(prefix) for prefix in _ALLOWED_CONTENT_PREFIXES)


def _extract_links(html: str, page_url: str) -> list[tuple[str, str, str]]:
    """Extract (normalized_url, anchor_text, surrounding_text) tuples from HTML."""
    soup = BeautifulSoup(html, "html.parser")
    links: list[tuple[str, str, str]] = []
    for tag in soup.find_all("a", href=True):
        href = tag.get("href")
        if not isinstance(href, str):
            continue
        norm = normalize_url(href, base_url=page_url)
        if not norm:
            continue
        anchor_text = tag.get_text(" ", strip=True)
        parent = tag.parent
        surrounding_text = parent.get_text(" ", strip=True)[:200] if parent else anchor_text
        links.append((norm, anchor_text, surrounding_text))
    return links


def crawl_site(
    start_url: str,
    description: str,
    max_depth: int = 3,
    max_pages: int = 25,
    timeout: float = 5.0,
    max_crawl_seconds: float = 10.0,
) -> list[CrawledPage]:
    """Crawl same-origin pages starting at start_url prioritized by query relevance."""
    seed_url = normalize_url(start_url)
    if not seed_url:
        return []

    query_tokens = tokenize_query(description)
    pages: list[CrawledPage] = []
    visited: set[str] = set()
    queued: set[str] = {seed_url}
    deadline = time.monotonic() + max_crawl_seconds

    counter = 0
    heap: list[tuple[float, int, int, str]] = [(0.0, 0, counter, seed_url)]

    with httpx.Client(
        follow_redirects=True,
        timeout=timeout,
        headers={"User-Agent": "ROCm-WebAgent/1.0"},
    ) as client:
        while heap and len(pages) < max_pages:
            if pages and time.monotonic() >= deadline:
                break
            _, depth, _, target_url = heapq.heappop(heap)
            if target_url in visited or depth > max_depth:
                continue
            visited.add(target_url)

            try:
                response = client.get(target_url)
            except httpx.HTTPError:
                continue

            if not (200 <= response.status_code < 300):
                continue

            final_url = normalize_url(str(response.url)) or target_url
            if not same_origin(final_url, seed_url):
                continue

            if final_url != target_url:
                if final_url in visited:
                    continue
                visited.add(final_url)

            content_type = response.headers.get("content-type", "")
            if not _is_supported_content_type(content_type):
                continue

            html_text = response.text
            pages.append(
                CrawledPage(
                    url=final_url,
                    status_code=response.status_code,
                    html=html_text,
                    content_type=content_type,
                    depth=depth,
                )
            )

            if depth >= max_depth:
                continue

            ctype_base = content_type.split(";", 1)[0].strip().lower()
            if ctype_base and "html" not in ctype_base:
                continue

            next_depth = depth + 1
            for cand_url, anchor_text, surrounding_text in _extract_links(html_text, final_url):
                if cand_url in visited or cand_url in queued:
                    continue
                if not same_origin(cand_url, seed_url):
                    continue
                queued.add(cand_url)
                rel_score = score_link(
                    query_tokens=query_tokens,
                    anchor_text=anchor_text,
                    url=cand_url,
                    surrounding_text=surrounding_text,
                    depth=next_depth,
                )
                counter += 1
                heapq.heappush(heap, (-rel_score, next_depth, counter, cand_url))

    return pages
