"""
Tool 3: save_memory — persist opportunities, profile and decisions across sessions.

This is the agent's long-term memory. Every opportunity discovered, every
decision taken (apply / skip / watch), and the user profile are stored in a
local SQLite database so the agent can:
  - avoid re-discovering the same opportunity twice
  - recall past decisions when the user comes back
  - learn from the user's acceptance/rejection pattern

No external service, no API key: pure local SQLite.
"""
from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime
from pathlib import Path

_DB_PATH = os.getenv(
    "OPPORTUNITYSCOUT_DB",
    str(Path(__file__).resolve().parents[1] / "data" / "memory.db"),
)


def _conn() -> sqlite3.Connection:
    Path(_DB_PATH).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(_DB_PATH)
    conn.row_factory = sqlite3.Row
    _init(conn)
    return conn


def _init(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS profile (
            key   TEXT PRIMARY KEY,
            value TEXT
        );
        CREATE TABLE IF NOT EXISTS opportunities (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            title       TEXT,
            url         TEXT UNIQUE,
            kind        TEXT,
            deadline    TEXT,
            location    TEXT,
            prize       TEXT,
            eligibility TEXT,
            snippet     TEXT,
            status      TEXT DEFAULT 'discovered',
            score       INTEGER,
            reason      TEXT,
            first_seen  TEXT,
            updated_at  TEXT
        );
        CREATE TABLE IF NOT EXISTS decisions (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            opportunity_id INTEGER,
            decision    TEXT,
            note        TEXT,
            created_at  TEXT
        );
        """
    )
    conn.commit()


def set_profile(key: str, value: str) -> dict:
    """Set or update a profile field (e.g. skills, location, goals)."""
    conn = _conn()
    conn.execute(
        "INSERT INTO profile(key, value) VALUES(?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (key, value),
    )
    conn.commit()
    conn.close()
    return {"key": key, "value": value, "saved": True}


def get_profile() -> dict:
    """Return the full stored profile as a dict."""
    conn = _conn()
    rows = conn.execute("SELECT key, value FROM profile").fetchall()
    conn.close()
    return {r["key"]: r["value"] for r in rows}


def save_opportunity(opp: dict) -> dict:
    """Insert or update an opportunity. Returns the row id."""
    conn = _conn()
    now = datetime.utcnow().isoformat(timespec="seconds")
    conn.execute(
        """
        INSERT INTO opportunities
            (title, url, kind, deadline, location, prize, eligibility,
             snippet, status, score, reason, first_seen, updated_at)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
        ON CONFLICT(url) DO UPDATE SET
            title=excluded.title, kind=excluded.kind,
            deadline=excluded.deadline, location=excluded.location,
            prize=excluded.prize, eligibility=excluded.eligibility,
            snippet=excluded.snippet, score=excluded.score,
            reason=excluded.reason, updated_at=excluded.updated_at
        """,
        (
            opp.get("title", ""), opp.get("url", ""), opp.get("kind", ""),
            opp.get("deadline", ""), opp.get("location", ""),
            opp.get("prize", ""), opp.get("eligibility", ""),
            opp.get("snippet", ""), opp.get("status", "discovered"),
            opp.get("score"), opp.get("reason", ""), now, now,
        ),
    )
    conn.commit()
    row = conn.execute(
        "SELECT id FROM opportunities WHERE url=?", (opp.get("url", ""),)
    ).fetchone()
    conn.close()
    return {"id": row["id"] if row else None, "url": opp.get("url", ""), "saved": True}


def set_decision(opportunity_id: int, decision: str, note: str = "") -> dict:
    """Record a decision (apply / skip / watch) for an opportunity."""
    conn = _conn()
    now = datetime.utcnow().isoformat(timespec="seconds")
    conn.execute(
        "INSERT INTO decisions(opportunity_id, decision, note, created_at) "
        "VALUES(?,?,?,?)",
        (opportunity_id, decision, note, now),
    )
    conn.execute(
        "UPDATE opportunities SET status=?, updated_at=? WHERE id=?",
        (decision, now, opportunity_id),
    )
    conn.commit()
    conn.close()
    return {"opportunity_id": opportunity_id, "decision": decision, "saved": True}


def list_opportunities(status: str | None = None, limit: int = 20) -> list[dict]:
    """List stored opportunities, optionally filtered by status."""
    conn = _conn()
    if status:
        rows = conn.execute(
            "SELECT * FROM opportunities WHERE status=? "
            "ORDER BY updated_at DESC LIMIT ?",
            (status, limit),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM opportunities ORDER BY updated_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def already_seen(url: str) -> bool:
    """Check whether an opportunity URL is already in memory."""
    conn = _conn()
    row = conn.execute(
        "SELECT 1 FROM opportunities WHERE url=?", (url,)
    ).fetchone()
    conn.close()
    return row is not None


# --- OpenAI tool schemas (function calling) ---
SCHEMA_SET_PROFILE = {
    "type": "function",
    "function": {
        "name": "set_profile",
        "description": (
            "Save or update a field of the student profile "
            "(e.g. skills, location, goals, education_level). "
            "The agent uses the stored profile to match eligibility."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "key": {"type": "string", "description": "Profile field name."},
                "value": {"type": "string", "description": "Field value."},
            },
            "required": ["key", "value"],
        },
    },
}

SCHEMA_GET_PROFILE = {
    "type": "function",
    "function": {
        "name": "get_profile",
        "description": (
            "Read the full stored student profile. Call this before matching "
            "eligibility so decisions are consistent across sessions."
        ),
        "parameters": {"type": "object", "properties": {}},
    },
}

SCHEMA_SAVE_OPP = {
    "type": "function",
    "function": {
        "name": "save_opportunity",
        "description": (
            "Persist a discovered opportunity to long-term memory so it is not "
            "lost between sessions and won't be re-discovered. "
            "Call this once an opportunity has been evaluated."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "url": {"type": "string"},
                "kind": {
                    "type": "string",
                    "description": "hackathon | scholarship | internship | cfp | competition",
                },
                "deadline": {"type": "string", "description": "ISO date if known."},
                "location": {"type": "string"},
                "prize": {"type": "string"},
                "eligibility": {"type": "string"},
                "snippet": {"type": "string"},
                "score": {"type": "integer", "description": "Match score 0-100."},
                "reason": {"type": "string", "description": "Why it matches or not."},
            },
            "required": ["title", "url"],
        },
    },
}

SCHEMA_LIST = {
    "type": "function",
    "function": {
        "name": "list_opportunities",
        "description": (
            "List opportunities already stored in memory, optionally filtered "
            "by status (discovered | apply | skip | watch). Use this to recall "
            "past results instead of re-searching."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "status": {
                    "type": "string",
                    "description": "Optional status filter.",
                },
                "limit": {"type": "integer", "default": 20},
            },
        },
    },
}

SCHEMA_DECISION = {
    "type": "function",
    "function": {
        "name": "set_decision",
        "description": (
            "Record a decision for an opportunity: apply, skip or watch. "
            "Updates its status and keeps an audit trail."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "opportunity_id": {"type": "integer"},
                "decision": {
                    "type": "string",
                    "description": "apply | skip | watch",
                },
                "note": {"type": "string"},
            },
            "required": ["opportunity_id", "decision"],
        },
    },
}
