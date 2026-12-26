"""
Tool 5: make_reminder — produce a .ics calendar file for an opportunity deadline.

The agent calls this so the user gets an importable calendar reminder. The .ics
file is also offered as a download in the UI. Zero external calendar API: pure
local file generation.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone


def _fmt_dt(dt: datetime) -> str:
    return dt.strftime("%Y%m%dT%H%M%SZ")


def make_reminder(
    title: str,
    deadline_iso: str,
    url: str = "",
    lead_days: int = 7,
) -> dict:
    """Create a .ics calendar entry with a reminder before the deadline.

    Args:
        title: opportunity / event title.
        deadline_iso: deadline in ISO format (YYYY-MM-DD or full ISO).
        url: opportunity link to embed in the event description.
        lead_days: how many days before the deadline to fire the reminder.

    Returns:
        Dict with: title, deadline, ics (the file content as a string).
    """
    # Parse the deadline. Be lenient about time component.
    try:
        if "T" in deadline_iso:
            dl = datetime.fromisoformat(deadline_iso.replace("Z", "+00:00"))
            if dl.tzinfo is None:
                dl = dl.replace(tzinfo=timezone.utc)
        else:
            dl = datetime.fromisoformat(deadline_iso).replace(tzinfo=timezone.utc)
    except ValueError:
        return {"error": f"Could not parse deadline: {deadline_iso}"}

    event_start = dl - timedelta(days=lead_days)
    alarm = event_start - timedelta(minutes=15)
    now = datetime.now(timezone.utc)

    description = f"Deadline: {title}\n"
    if url:
        description += f"Link: {url}\n"
    description += f"Actual deadline: {dl.date().isoformat()}"

    ics = (
        "BEGIN:VCALENDAR\n"
        "VERSION:2.0\n"
        "PRODID:-//OpportunityScout//EN\n"
        "BEGIN:VEVENT\n"
        f"UID:{now.timestamp()}@opportunityscout\n"
        f"DTSTAMP:{_fmt_dt(now)}\n"
        f"DTSTART:{_fmt_dt(event_start)}\n"
        f"DTEND:{_fmt_dt(event_start + timedelta(hours=1))}\n"
        f"SUMMARY:{title} (reminder)\n"
        f"DESCRIPTION:{description}\n"
        "BEGIN:VALARM\n"
        "ACTION:DISPLAY\n"
        f"TRIGGER:{_fmt_dt(alarm)}\n"
        f"DESCRIPTION:{title} deadline approaching\n"
        "END:VALARM\n"
        "END:VEVENT\n"
        "END:VCALENDAR\n"
    )
    return {
        "title": title,
        "deadline": dl.date().isoformat(),
        "lead_days": lead_days,
        "ics": ics,
    }


SCHEMA = {
    "type": "function",
    "function": {
        "name": "make_reminder",
        "description": (
            "Create an importable .ics calendar reminder for an opportunity "
            "deadline. The reminder fires N days before the deadline. "
            "Call this when an opportunity is marked 'apply' or 'watch'."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "Opportunity / event title."},
                "deadline_iso": {
                    "type": "string",
                    "description": "Deadline in ISO format (YYYY-MM-DD).",
                },
                "url": {"type": "string", "description": "Opportunity link."},
                "lead_days": {
                    "type": "integer",
                    "description": "Days before deadline to fire the reminder (default 7).",
                    "default": 7,
                },
            },
            "required": ["title", "deadline_iso"],
        },
    },
}
