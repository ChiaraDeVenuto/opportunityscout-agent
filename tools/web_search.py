"""
Tool 1: web_search — multi-source opportunity search, zero API key.

Searches three free, no-auth, no-key public APIs and aggregates results:
  1. HackerNews Algolia API  — tech opportunities, hackathons, launches, discussions
  2. arXiv API              — call-for-papers, research, academic opportunities
  3. Wikipedia API          — background knowledge on topics, organizations, programs

Each source returns structured JSON/XML. We normalize to a common shape:
  {title, url, snippet, source}

The agent uses this to discover hackathons, scholarships, internships, CFPs.
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET

import requests

_HEADERS = {
    "User-Agent": "OpportunityScout/1.0 (student opportunity agent)",
    "Accept-Language": "en-US,en;q=0.9",
}

_HN_API = "https://hn.algolia.com/api/v1/search"
_ARXIV_API = "http://export.arxiv.org/api/query"
_WIKI_API = "https://en.wikipedia.org/w/api.php"


def _search_hackernews(query: str, limit: int) -> list[dict]:
    """Search HackerNews stories via the Algolia-powered API."""
    import time
    for attempt in range(3):
        try:
            r = requests.get(
                _HN_API,
                params={"query": query, "tags": "story", "hitsPerPage": str(limit)},
                headers=_HEADERS,
                timeout=12,
            )
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(2 * (attempt + 1))
                continue
            r.raise_for_status()
            hits = r.json().get("hits", [])
            out: list[dict] = []
            for h in hits:
                url = h.get("url") or f"https://news.ycombinator.com/item?id={h.get('objectID','')}"
                out.append({
                    "title": h.get("title") or "(untitled)",
                    "url": url,
                    "snippet": f"HackerNews · {h.get('points',0)} points · {h.get('num_comments',0)} comments · {h.get('author','')}",
                    "source": "hackernews",
                })
            return out
        except requests.RequestException as exc:
            if attempt < 2:
                time.sleep(2 * (attempt + 1))
                continue
            return [{"error": f"HackerNews search failed: {exc}", "source": "hackernews"}]
    return []


def _search_arxiv(query: str, limit: int) -> list[dict]:
    """Search arXiv for papers / CFPs."""
    try:
        r = requests.get(
            _ARXIV_API,
            params={
                "search_query": f"all:{query}",
                "max_results": str(limit),
                "sortBy": "relevance",
            },
            headers=_HEADERS,
            timeout=12,
        )
        r.raise_for_status()
        out: list[dict] = []
        ns = {"a": "http://www.w3.org/2005/Atom"}
        root = ET.fromstring(r.text)
        for entry in root.findall("a:entry", ns):
            title = entry.find("a:title", ns)
            id_el = entry.find("a:id", ns)
            summary = entry.find("a:summary", ns)
            out.append({
                "title": (title.text.strip().replace("\n", " ") if title is not None and title.text else "(untitled)"),
                "url": (id_el.text.strip() if id_el is not None and id_el.text else ""),
                "snippet": (summary.text.strip().replace("\n", " ")[:200] if summary is not None and summary.text else "") + " [arXiv paper]",
                "source": "arxiv",
            })
        return out
    except (requests.RequestException, ET.ParseError) as exc:
        return [{"error": f"arXiv search failed: {exc}", "source": "arxiv"}]


def _search_wikipedia(query: str, limit: int) -> list[dict]:
    """Search Wikipedia for background knowledge."""
    try:
        r = requests.get(
            _WIKI_API,
            params={
                "action": "query",
                "list": "search",
                "srsearch": query,
                "format": "json",
                "srlimit": str(limit),
            },
            headers=_HEADERS,
            timeout=12,
        )
        r.raise_for_status()
        results = r.json().get("query", {}).get("search", [])
        out: list[dict] = []
        for res in results:
            snippet = re.sub(r"<[^>]+>", "", res.get("snippet", ""))
            out.append({
                "title": res.get("title", "(untitled)"),
                "url": f"https://en.wikipedia.org/?curid={res.get('pageid','')}",
                "snippet": snippet[:200] + " [Wikipedia]",
                "source": "wikipedia",
            })
        return out
    except requests.RequestException as exc:
        return [{"error": f"Wikipedia search failed: {exc}", "source": "wikipedia"}]


def web_search(query: str, max_results: int = 6) -> list[dict]:
    """Search multiple public sources for opportunities matching the query.

    Aggregates results from HackerNews, arXiv and Wikipedia. Each result has:
    title, url, snippet, source.

    Args:
        query: natural-language search query (e.g. "AI hackathons January 2027").
        max_results: max results PER SOURCE (default 6).

    Returns:
        A flat list of dicts with keys: title, url, snippet, source.
    """
    hn = _search_hackernews(query, max_results)
    arxiv = _search_arxiv(query, max_results)
    wiki = _search_wikipedia(query, max_results)
    return hn + arxiv + wiki


# --- OpenAI tool schema (function calling) ---
SCHEMA = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": (
            "Search multiple public sources (HackerNews, arXiv, Wikipedia) for "
            "opportunities: hackathons, scholarships, internships, CFPs, "
            "competitions. Returns aggregated results with title, url, snippet "
            "and source. Each source covers a different angle: HackerNews for "
            "tech events and launches, arXiv for academic/research opportunities, "
            "Wikipedia for background on programs and organizations."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Natural-language search query.",
                },
                "max_results": {
                    "type": "integer",
                    "description": "Max results per source (default 6).",
                    "default": 6,
                },
            },
            "required": ["query"],
        },
    },
}
