"""
Guided pipeline — a robust fallback for smaller LLMs.

The free-form ReAct loop can struggle with models under ~7B parameters: they
loop, repeat tool calls, or forget the plan. The guided pipeline instead
decomposes the goal into a fixed sequence of phases and, within each phase,
makes a SINGLE focused LLM call with a tight, unambiguous instruction.

Phases:
  1. Profile — extract/infer the student profile from the goal
  2. Search — run web_search and let the LLM pick the top candidates
  3. Read  — fetch_page on each candidate, extract deadline + eligibility
  4. Score — evaluate eligibility against the profile, assign 0-100
  5. Save  — persist each opportunity to memory
  6. Draft + reminder — for the top matches, generate application + .ics
  7. Summarize — produce the final structured Markdown answer

Each phase is a single, bounded LLM call with a clear schema. No multi-turn
tool loop, no risk of infinite repetition.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from opportunityscout.llm import chat
from tools import fetch_page, make_reminder, memory, web_search
from tools import draft_application as draft_tool
from tools.draft_application import draft_application


@dataclass
class GuidedRun:
    goal: str
    phase: str = "starting"
    steps: list[dict] = field(default_factory=list)
    final_answer: str = ""
    status: str = "running"


def _llm(system: str, user: str, temperature: float = 0.3) -> str:
    comp = chat(
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=temperature,
        max_tokens=900,
    )
    return (comp.choices[0].message.content or "").strip()


def _extract_json(text: str) -> dict | list | None:
    """Best-effort JSON extraction from an LLM response that may include prose."""
    # Try direct parse first.
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # Try to find a JSON block fenced or embedded.
    for marker in ("```json", "```"):
        if marker in text:
            start = text.find(marker) + len(marker)
            end = text.find("```", start)
            if end > start:
                try:
                    return json.loads(text[start:end].strip())
                except json.JSONDecodeError:
                    continue
    # Try the first {...} or [...] block.
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        s = text.find(open_ch)
        e = text.rfind(close_ch)
        if s >= 0 and e > s:
            try:
                return json.loads(text[s : e + 1])
            except json.JSONDecodeError:
                continue
    return None


# ---------------------------------------------------------------- Phase 1
def _phase_profile(goal: str, run: GuidedRun) -> dict:
    existing = memory.get_profile()
    if existing:
        run.steps.append({"phase": "profile", "action": "loaded", "data": existing})
        return existing
    system = (
        "You extract a student profile from a goal statement. "
        "Return ONLY a JSON object with these keys if present: "
        "location, skills, education_level, interests, eligibility_notes. "
        "Omit a key if it is not inferable. No prose, no markdown fences."
    )
    raw = _llm(system, goal)
    profile = _extract_json(raw) or {}
    if isinstance(profile, dict):
        for k, v in profile.items():
            memory.set_profile(k, str(v))
    run.steps.append({"phase": "profile", "action": "inferred", "data": profile})
    return profile if isinstance(profile, dict) else {}


# ---------------------------------------------------------------- Phase 2
def _phase_search(goal: str, run: GuidedRun, n_searches: int = 2) -> list[dict]:
    system = (
        "You generate search queries to find student opportunities. "
        "Each query should target real, upcoming events — not academic papers. "
        "Use words like 'hackathon', 'register', 'apply', 'deadline', '2027'. "
        "Return ONLY a JSON array of strings. "
        f"Generate exactly {n_searches} queries. No prose."
    )
    # Don't rely on the LLM to generate good queries — small models produce
    # queries that don't match HN's relevance search. Extract keywords from
    # the goal and build template queries guaranteed to contain 'hackathon'.
    raw = _llm(system, goal)
    queries = _extract_json(raw)
    if not isinstance(queries, list) or not queries:
        queries = []
    # Ensure queries are strings.
    queries = [str(q) for q in queries if q][:n_searches]
    # ALWAYS add the canonical 'hackathon 2027' query — HN Algolia uses exact
    # word matching, so long LLM-generated queries return 0 results.
    # This single short query reliably returns real upcoming events.
    if "hackathon 2027" not in [q.lower() for q in queries]:
        queries.append("hackathon 2027")
    # Also add a query derived from the goal's first meaningful words.
    goal_words = [w for w in goal.replace(",", " ").split() if len(w) > 3][:4]
    if goal_words:
        derived = " ".join(goal_words) + " hackathon"
        if derived not in queries:
            queries.append(derived)
    all_hits: list[dict] = []
    for q in queries:
        # Run each source separately with its own limit so no source dominates.
        hn_hits = web_search._search_hackernews(q, 5)
        arxiv_hits = web_search._search_arxiv(q, 3)
        wiki_hits = web_search._search_wikipedia(q, 3)
        for batch in (hn_hits, arxiv_hits, wiki_hits):
            if isinstance(batch, list):
                all_hits.extend(batch)
    # Dedupe by url.
    seen: set[str] = set()
    unique: list[dict] = []
    for h in all_hits:
        u = h.get("url", "")
        if u and u not in seen:
            seen.add(u)
            unique.append(h)
    # Prioritize non-arxiv results (real event listings over papers).
    unique.sort(key=lambda h: 0 if "arxiv.org" not in h.get("url", "") else 1)
    run.steps.append(
        {"phase": "search", "action": f"{len(unique)} results", "queries": queries}
    )
    return unique[:8]


# ---------------------------------------------------------------- Phase 3
def _phase_read(candidates: list[dict], run: GuidedRun) -> list[dict]:
    enriched: list[dict] = []
    for c in candidates:
        url = c.get("url", "")
        if not url or "arxiv.org" in url:
            # arXiv pages are abstracts, not listings; keep snippet only.
            c["page_text"] = c.get("snippet", "")[:400]
            c["dates"] = []
            enriched.append(c)
            continue
        page = fetch_page.fetch_page(url)
        if "error" in page:
            c["page_text"] = ""
            c["dates"] = []
        else:
            c["page_text"] = page.get("text", "")[:1200]
            c["dates"] = page.get("dates", [])
            c["title"] = c.get("title") or page.get("title", "")
        enriched.append(c)
    run.steps.append({"phase": "read", "action": f"{len(enriched)} pages read"})
    return enriched


# ---------------------------------------------------------------- Phase 4+5
def _phase_score_save(opps: list[dict], profile: dict, goal: str, run: GuidedRun) -> list[dict]:
    # Pre-classify based on source: HN results are real events, arXiv are papers.
    # This deterministic step avoids the LLM mislabeling papers as hackathons.
    for opp in opps:
        url = opp.get("url", "")
        if "arxiv.org" in url:
            opp["source_kind"] = "paper"
        elif "wikipedia.org" in url:
            opp["source_kind"] = "reference"
        else:
            opp["source_kind"] = "event"

    system = (
        "You are an eligibility evaluator. For each opportunity, evaluate whether "
        "the student profile matches. IMPORTANT: items marked source_kind='paper' "
        "are academic papers, NOT real events — set their kind to 'paper' and a "
        "low score (0-30). Items marked source_kind='reference' are Wikipedia "
        "articles, NOT events — set kind to 'reference' and score 0. Only items "
        "marked source_kind='event' can be hackathons/scholarships/etc. "
        "Return ONLY a JSON array, same length as input, each item with keys: "
        "score (integer 0-100), reason (short string), kind (one of: hackathon, "
        "scholarship, internship, cfp, competition, paper, reference, other). "
        "No prose."
    )
    payload = json.dumps(
        {"profile": profile, "goal": goal, "opportunities": opps}, indent=2
    )
    raw = _llm(system, payload, temperature=0.2)
    scores = _extract_json(raw)
    if not isinstance(scores, list) or len(scores) != len(opps):
        # Fallback: deterministic scoring based on source_kind.
        scores = []
        for opp in opps:
            sk = opp.get("source_kind", "other")
            if sk == "event":
                scores.append({"score": 70, "reason": "real event listing", "kind": "hackathon"})
            elif sk == "paper":
                scores.append({"score": 20, "reason": "academic paper, not an event", "kind": "paper"})
            else:
                scores.append({"score": 10, "reason": "reference article, not an event", "kind": "reference"})
    saved: list[dict] = []
    for opp, sc in zip(opps, scores):
        sc = sc if isinstance(sc, dict) else {}
        deadline = (opp.get("dates") or [None])
        deadline = deadline[0] if deadline else ""
        # Override kind based on source if LLM got it wrong.
        sk = opp.get("source_kind", "other")
        kind = sc.get("kind", "other")
        if sk == "paper" and kind not in ("paper", "reference"):
            kind = "paper"
        if sk == "reference" and kind != "reference":
            kind = "reference"
        record = {
            "title": opp.get("title", "")[:200],
            "url": opp.get("url", ""),
            "kind": kind,
            "deadline": deadline,
            "snippet": opp.get("snippet", "")[:300],
            "score": int(sc.get("score", 50)),
            "reason": sc.get("reason", ""),
        }
        memory.save_opportunity(record)
        saved.append(record)
    # Sort by score descending so best come first.
    saved.sort(key=lambda x: x.get("score", 0), reverse=True)
    run.steps.append({"phase": "score_save", "action": f"{len(saved)} saved"})
    return saved


# ---------------------------------------------------------------- Phase 6
def _phase_draft_reminder(saved: list[dict], run: GuidedRun) -> list[dict]:
    extras: list[dict] = []
    # Pick top 2 by score.
    top = sorted(saved, key=lambda x: x.get("score", 0), reverse=True)[:2]
    for opp in top:
        if opp.get("score", 0) < 60 or not opp.get("deadline"):
            continue
        # Draft
        draft = draft_application(opp)
        # Reminder
        rem = make_reminder.make_reminder(
            title=opp.get("title", ""),
            deadline_iso=opp.get("deadline", ""),
            url=opp.get("url", ""),
        )
        extras.append({"opportunity": opp.get("title", ""), "draft": draft.get("draft", ""), "reminder": rem.get("ics", "")})
    run.steps.append({"phase": "draft_reminder", "action": f"{len(extras)} drafts/reminders"})
    return extras


# ---------------------------------------------------------------- Phase 7
def _phase_summarize(saved: list[dict], extras: list[dict], run: GuidedRun) -> str:
    # Only show real events in the main table; mention papers/references separately.
    events = [s for s in saved if s.get("kind") in ("hackathon", "scholarship", "internship", "cfp", "competition")]
    others = [s for s in saved if s.get("kind") in ("paper", "reference", "other")]
    system = (
        "You write a final structured Markdown summary for the user. "
        "Include: a short intro line, a Markdown table of the top EVENTS "
        "(columns: Title, Kind, Deadline, Score, Link), a 'Next actions' section "
        "with 2-3 bullets, and a note on any application drafts or reminders "
        "created. Only include real events (hackathon, scholarship, etc.) in the "
        "table, NOT papers or reference articles. Be concise. Do not invent "
        "opportunities not in the data."
    )
    user = json.dumps({"events": events, "others_count": len(others), "extras": extras}, indent=2, default=str)
    answer = _llm(system, user, temperature=0.4)
    run.steps.append({"phase": "summarize", "action": "final answer generated"})
    return answer


def run_guided(goal: str) -> GuidedRun:
    """Run the guided pipeline on a user goal."""
    r = GuidedRun(goal=goal)
    try:
        r.phase = "profile"
        profile = _phase_profile(goal, r)
        r.phase = "search"
        candidates = _phase_search(goal, r)
        if not candidates:
            r.final_answer = "No opportunities found. Try rephrasing the goal."
            r.status = "done"
            return r
        r.phase = "read"
        enriched = _phase_read(candidates, r)
        r.phase = "score"
        saved = _phase_score_save(enriched, profile, goal, r)
        r.phase = "draft"
        extras = _phase_draft_reminder(saved, r)
        r.phase = "summarize"
        r.final_answer = _phase_summarize(saved, extras, r)
        r.status = "done"
    except Exception as exc:  # noqa: BLE001
        r.status = "error"
        r.final_answer = f"Pipeline error at phase '{r.phase}': {exc}"
    return r
