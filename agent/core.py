"""
OpportunityScout Agent — the agentic core.

The agent receives a high-level goal (e.g. "find AI hackathons I can join in
January") and autonomously decides which tools to call, in which order, to
fulfill it. It uses the OpenAI function-calling protocol: the LLM proposes a
tool call, the harness executes it and feeds the result back, and the loop
repeats until the LLM produces a final answer with no tool call.

Tools available:
  - web_search        : discover opportunities
  - fetch_page         : read a listing + extract deadlines
  - set_profile        : store a profile field
  - get_profile        : read the full profile
  - save_opportunity   : persist an evaluated opportunity
  - list_opportunities : recall past results from memory
  - set_decision       : record apply / skip / watch
  - draft_application  : generate a first-draft application
  - make_reminder      : produce a .ics calendar reminder

The harness enforces a maximum number of iterations to stay bounded.
"""
from __future__ import annotations

import json
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable

from opportunityscout.llm import chat, get_backend, get_model_name
from tools import (
    draft_application,
    fetch_page,
    make_reminder,
    memory,
    web_search,
)

MAX_STEPS = 14

_SYSTEM_PROMPT = """You are OpportunityScout, an autonomous AI agent that helps students find and apply to opportunities (hackathons, scholarships, internships, call-for-papers, competitions).

You operate step by step. At each step you decide which tool to call based on the user's goal and what you have learned so far. You NEVER ask the user to do work you can do yourself.

OPERATING RULES (follow strictly):
1. Start by reading the stored profile with get_profile. If it is empty, infer a minimal profile from the user's message and save it with set_profile. Do NOT ask the user questions unless absolutely necessary.
2. Use web_search to discover opportunities matching the goal. Run AT MOST 2 searches with different query angles.
3. From the search results, pick the 2-3 most promising opportunities. For each, call fetch_page to read the listing and extract the deadline and eligibility.
4. Evaluate eligibility against the stored profile. Be honest: if the user is not eligible, say so and do not recommend it.
5. Persist every evaluated opportunity with save_opportunity, including a match score 0-100 and a short reason.
6. For the top 1-2 opportunities you recommend, call draft_application and make_reminder.
7. After saving opportunities to memory, produce your final answer.

ANTI-LOOP RULES (critical):
- NEVER call web_search more than 3 times in one run.
- If a search returns results, do NOT search again with a similar query. Move to fetch_page.
- If a search returns empty or errors, try ONE different query angle, then move on regardless.
- If fetch_page fails for a URL, skip that opportunity and try another from the search results. Do NOT retry the same URL.
- After evaluating results, always move to save_opportunity, then to your final answer. Do NOT loop.

FINAL ANSWER FORMAT:
Produce a clear, structured Markdown summary with:
- A table of the top recommended opportunities (title, deadline, score, link)
- Next actions for the user
- Any .ics reminders or application drafts created

Be concise. Use the tools. Do not narrate every thought — act, then summarize.

EXAMPLE TRACE (follow this pattern):
User: "Find me 2 AI hackathons."
You: [call get_profile] -> {}
You: [call set_profile key="interests" value="AI hackathons"]
You: [call web_search query="AI hackathon 2027 international"]
You: [call fetch_page url="<first result url>"]
You: [call save_opportunity title="..." url="..." deadline="..." score=80 reason="..."]
You: [call fetch_page url="<second result url>"]
You: [call save_opportunity title="..." url="..." deadline="..." score=65 reason="..."]
You: [call make_reminder title="..." deadline_iso="..." url="..."]
You: [final answer: Markdown table + next actions]

Notice: web_search is called ONCE, then you move to fetch_page. You do NOT call web_search again."""

_TOOL_FUNCS: dict[str, Callable[..., Any]] = {
    "web_search": web_search.web_search,
    "fetch_page": fetch_page.fetch_page,
    "set_profile": memory.set_profile,
    "get_profile": memory.get_profile,
    "save_opportunity": memory.save_opportunity,
    "list_opportunities": memory.list_opportunities,
    "set_decision": memory.set_decision,
    "draft_application": draft_application.draft_application,
    "make_reminder": make_reminder.make_reminder,
}

_TOOL_SCHEMAS = [
    web_search.SCHEMA,
    fetch_page.SCHEMA,
    memory.SCHEMA_SET_PROFILE,
    memory.SCHEMA_GET_PROFILE,
    memory.SCHEMA_SAVE_OPP,
    memory.SCHEMA_LIST,
    memory.SCHEMA_DECISION,
    draft_application.SCHEMA,
    make_reminder.SCHEMA,
]


# Per-tool call budget. Prevents the model from looping on one tool.
_TOOL_BUDGETS: dict[str, int] = {
    "web_search": 3,
    "fetch_page": 6,
    "set_profile": 8,
    "get_profile": 2,
    "save_opportunity": 12,
    "list_opportunities": 3,
    "set_decision": 8,
    "draft_application": 4,
    "make_reminder": 6,
}


@dataclass
class StepLog:
    step: int
    tool: str
    args: dict
    result_preview: str
    error: str | None = None


@dataclass
class AgentRun:
    goal: str
    steps: list[StepLog] = field(default_factory=list)
    final_answer: str = ""
    status: str = "running"
    tool_counts: dict[str, int] = field(default_factory=dict)


def _execute_tool(name: str, args: dict) -> tuple[Any, str | None]:
    fn = _TOOL_FUNCS.get(name)
    if fn is None:
        return None, f"Unknown tool: {name}"
    try:
        result = fn(**args)
        return result, None
    except Exception as exc:  # noqa: BLE001
        tb = traceback.format_exc(limit=2)
        return None, f"{exc}\n{tb}"


def _preview(obj: Any, limit: int = 300) -> str:
    try:
        s = json.dumps(obj, default=str, ensure_ascii=False)
    except (TypeError, ValueError):
        s = str(obj)
    return s if len(s) <= limit else s[:limit] + " […]"


def run(goal: str) -> AgentRun:
    """Run the agent on a user goal. Returns the full run trace."""
    run_state = AgentRun(goal=goal)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": goal},
    ]

    for step in range(1, MAX_STEPS + 1):
        try:
            completion = chat(messages=messages, tools=_TOOL_SCHEMAS)
        except Exception as exc:  # noqa: BLE001
            run_state.status = "error"
            run_state.final_answer = f"LLM call failed: {exc}"
            return run_state

        choice = completion.choices[0]
        msg = choice.message
        # Record the assistant message (with any tool_calls) in history.
        assistant_record: dict[str, Any] = {"role": "assistant", "content": msg.content or ""}
        if msg.tool_calls:
            assistant_record["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                for tc in msg.tool_calls
            ]
        messages.append(assistant_record)

        if not msg.tool_calls:
            # No tool call => final answer.
            run_state.final_answer = msg.content or ""
            run_state.status = "done"
            return run_state

        for tc in msg.tool_calls:
            name = tc.function.name
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError as je:
                args = {}
                result, err = None, f"Bad tool args JSON: {je}"
            else:
                # Budget enforcement: stop a model that keeps calling the same tool.
                count = run_state.tool_counts.get(name, 0) + 1
                budget = _TOOL_BUDGETS.get(name, 10)
                if count > budget:
                    result, err = (
                        None,
                        f"Tool '{name}' has reached its call budget ({budget}). "
                        "Move on to a different tool or produce your final answer.",
                    )
                else:
                    # Deduplication: identical tool+args as a previous step.
                    dup = any(
                        s.tool == name and s.args == args and s.error is None
                        for s in run_state.steps
                    )
                    if dup:
                        result, err = (
                            None,
                            f"You already called {name} with these exact arguments. "
                            "Do not repeat. Use a different query or move to fetch_page / save_opportunity.",
                        )
                    else:
                        result, err = _execute_tool(name, args)
                run_state.tool_counts[name] = count

            preview = _preview(result if err is None else err)
            run_state.steps.append(
                StepLog(
                    step=step,
                    tool=name,
                    args=args,
                    result_preview=preview,
                    error=err,
                )
            )
            # Feed the tool result back to the model.
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": preview,
                }
            )

    run_state.status = "max_steps"
    run_state.final_answer = (
        "Reached the maximum number of reasoning steps. "
        "Here is what I have so far — see the step log for details."
    )
    return run_state


def agent_info() -> dict:
    return {
        "model": get_model_name(),
        "backend": get_backend(),
        "tools": [s["function"]["name"] for s in _TOOL_SCHEMAS],
        "max_steps": MAX_STEPS,
    }
