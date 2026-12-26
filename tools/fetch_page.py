"""
Tool 2: fetch_page — retrieve and clean the text of an opportunity page.

The agent calls this after web_search to read the full description of a
promising opportunity. Returns cleaned text capped to a token-safe length,
plus any dates that look like deadlines.
"""
from __future__ import annotations

import re
from datetime import datetime

import requests
from bs4 import BeautifulSoup

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    )
}

# Patterns that capture dates in many formats:
#   Dec 25, 2026 / 25 Dec 2026 / 2026-12-25 / 25/12/2026 / December 25 2026
_DATE_PATTERNS = [
    r"\b(\d{4}-\d{2}-\d{2})\b",
    r"\b(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})\b",
    r"\b(\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{4})\b",
    r"\b((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+\d{4})\b",
]

_MAX_CHARS = 6000


def fetch_page(url: str) -> dict:
    """Fetch a web page and return cleaned text plus any dates found.

    Args:
        url: full URL of the opportunity page.

    Returns:
        Dict with keys: url, title, text (truncated), dates (list of strings).
    """
    try:
        resp = requests.get(url, headers=_HEADERS, timeout=15)
        resp.raise_for_status()
    except requests.RequestException as exc:
        return {"url": url, "error": f"Fetch failed: {exc}", "text": "", "dates": []}

    soup = BeautifulSoup(resp.text, "html.parser")
    # Drop noise tags.
    for tag in soup(["script", "style", "nav", "footer", "header", "noscript"]):
        tag.decompose()
    title = (soup.title.string.strip() if soup.title and soup.title.string else "")[:200]
    text = soup.get_text(separator=" ", strip=True)
    text = re.sub(r"\s+", " ", text)
    if len(text) > _MAX_CHARS:
        text = text[:_MAX_CHARS] + " […]"

    dates = _extract_dates(text)
    return {"url": url, "title": title, "text": text, "dates": dates}


def _extract_dates(text: str) -> list[str]:
    found: list[str] = []
    for pattern in _DATE_PATTERNS:
        for m in re.finditer(pattern, text, re.IGNORECASE):
            d = m.group(1).strip()
            if d not in found:
                found.append(d)
    # Best-effort normalization: try to parse and re-emit ISO if possible.
    normalized: list[str] = []
    for d in found[:10]:
        iso = _try_iso(d)
        normalized.append(iso or d)
    return normalized


def _try_iso(s: str) -> str | None:
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y", "%d-%m-%Y",
                "%d %b %Y", "%B %d, %Y", "%b %d, %Y", "%B %d %Y"):
        try:
            return datetime.strptime(s, fmt).date().isoformat()
        except ValueError:
            continue
    return None


SCHEMA = {
    "type": "function",
    "function": {
        "name": "fetch_page",
        "description": (
            "Fetch the full text of a web page (an opportunity listing) and "
            "extract any dates that may be deadlines. Call this after "
            "web_search to read the details of a specific opportunity."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "Full URL of the page to fetch.",
                },
            },
            "required": ["url"],
        },
    },
}
