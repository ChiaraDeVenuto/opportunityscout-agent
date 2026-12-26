"""
Tool 4: draft_application — generate a first-draft application for an opportunity.

The agent calls this once it has decided an opportunity is worth applying to.
It assembles a structured application draft (cover note + bullet points) using
the stored student profile and the opportunity details. Output is returned as
text the user can review and edit.
"""
from __future__ import annotations

import json
from typing import Any

from opportunityscout.llm import chat
from tools.memory import get_profile


def draft_application(opportunity: dict) -> dict:
    """Generate an application draft for the given opportunity.

    Args:
        opportunity: dict with at least title, url; ideally also deadline,
                     eligibility, snippet.

    Returns:
        Dict with: opportunity_title, url, draft (markdown text).
    """
    profile = get_profile()
    if not profile:
        profile = {"note": "No profile stored yet. Draft is generic."}

    system = (
        "You are an expert application writer for students. "
        "Given a student profile and an opportunity, write a concise, specific, "
        "persuasive first-draft application in Markdown. "
        "Do NOT invent facts that are not in the profile. "
        "If a piece of info is missing, write [FILL IN: <what>] instead. "
        "Structure: a 2-sentence hook, a 'Why me' section with 3 bullets, "
        "a 'Why this opportunity' section, and a closing line. "
        "Keep it under 200 words. Plain English."
    )
    user_msg = (
        f"STUDENT PROFILE:\n{json.dumps(profile, indent=2)}\n\n"
        f"OPPORTUNITY:\n{json.dumps(opportunity, indent=2)}\n\n"
        "Write the application draft now."
    )
    try:
        comp = chat(
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.5,
            max_tokens=700,
        )
        draft = comp.choices[0].message.content.strip()
    except Exception as exc:  # noqa: BLE001
        draft = f"[Draft generation failed: {exc}]"

    return {
        "opportunity_title": opportunity.get("title", ""),
        "url": opportunity.get("url", ""),
        "draft": draft,
    }


SCHEMA = {
    "type": "function",
    "function": {
        "name": "draft_application",
        "description": (
            "Generate a first-draft application for an opportunity using the "
            "stored student profile. Returns Markdown text the user can edit. "
            "Call this only after set_decision with 'apply' or when the user "
            "asks for a draft."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "url": {"type": "string"},
                "deadline": {"type": "string", "description": "ISO date if known."},
                "eligibility": {"type": "string"},
                "snippet": {"type": "string"},
            },
            "required": ["title", "url"],
        },
    },
}
