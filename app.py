"""
OpportunityScout — Streamlit frontend.

A clean, branded UI for the OpportunityScout agent. The user types a goal, the
agent runs autonomously (tool calls visible live in the UI), and the final
structured answer is rendered. Past runs and saved opportunities are browsable.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

# Make the local package importable when running `streamlit run app.py`.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st  # noqa: E402

from agent.core import agent_info, run as agent_run  # noqa: E402
from agent.guided import run_guided  # noqa: E402
from tools.memory import list_opportunities, get_profile  # noqa: E402

# --- Page config -----------------------------------------------------------
st.set_page_config(
    page_title="OpportunityScout — AI Agent",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Brand CSS -------------------------------------------------------------
st.markdown(
    """
    <style>
      /* Global font + contrast */
      html, body, [class*="css"] {
        font-family: 'Inter', 'Segoe UI', system-ui, sans-serif;
      }
      .main .block-container {
        max-width: 1100px;
        padding-top: 1.5rem;
      }
      /* Hero */
      .hero {
        background: linear-gradient(120deg, #0f2027 0%, #203a43 50%, #2c5364 100%);
        padding: 2rem 2rem 1.6rem 2rem;
        border-radius: 14px;
        color: #ffffff;
        margin-bottom: 1.4rem;
      }
      .hero h1 {
        font-size: 2.1rem;
        margin: 0 0 0.3rem 0;
        font-weight: 700;
        letter-spacing: -0.02em;
      }
      .hero p {
        font-size: 1.05rem;
        margin: 0;
        opacity: 0.92;
      }
      .hero .badge {
        display: inline-block;
        background: rgba(255,255,255,0.16);
        color: #ffffff;
        padding: 0.2rem 0.7rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-top: 0.7rem;
      }
      /* Step log cards */
      .step-card {
        border-left: 3px solid #2c5364;
        background: #f7f9fb;
        padding: 0.6rem 0.9rem;
        border-radius: 6px;
        margin-bottom: 0.5rem;
      }
      .step-card .tool {
        font-family: 'JetBrains Mono', monospace;
        font-weight: 600;
        color: #0f2027;
      }
      .step-card .err {
        color: #b00020;
      }
      /* Answer box */
      .answer-box {
        background: #ffffff;
        border: 1px solid #e3e8ee;
        border-radius: 10px;
        padding: 1.2rem 1.4rem;
      }
      /* Footer */
      .footer {
        margin-top: 2rem;
        padding-top: 1rem;
        border-top: 1px solid #e3e8ee;
        font-size: 0.78rem;
        color: #6b7280;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- Hero ------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
      <h1>🎯 OpportunityScout Agent</h1>
      <p>An autonomous AI agent that discovers, evaluates and tracks student
      opportunities — hackathons, scholarships, internships and CFPs — so you
      never miss a deadline.</p>
      <span class="badge">Team ChiaraDev · AI Agent Hackathon 2026 · Cosmicraft Labs</span>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Sidebar: agent info + memory -----------------------------------------
with st.sidebar:
    st.header("⚙️ Agent")
    info = agent_info()
    st.caption("Backend")
    st.code(info["backend"], language="text")
    st.caption(f"Model: `{info['model']}`")
    st.caption(f"Max reasoning steps: {info['max_steps']}")
    st.caption("Available tools")
    st.write(", ".join(f"`{t}`" for t in info["tools"]))

    st.divider()
    st.header("🧠 Memory")
    prof = get_profile()
    if prof:
        st.caption("Stored profile")
        st.json(prof)
    else:
        st.caption("No profile yet — the agent will build one from your goal.")

    st.divider()
    st.header("🗃️ Saved opportunities")
    saved = list_opportunities(limit=50)
    if saved:
        st.caption(f"{len(saved)} in memory")
        for o in saved[:8]:
            st.write(f"- **{o['title'][:60]}** — {o.get('status', '?')} — score {o.get('score','—')}")
    else:
        st.caption("Nothing saved yet.")


# --- Main: goal input ------------------------------------------------------
st.subheader("What are you looking for?")
st.caption("Describe a goal. The agent will search, evaluate, and save opportunities autonomously.")
default_goal = (
    "I am an Italian university student skilled in Python, AI/ML and cybersecurity. "
    "Find me 3 hackathons and 2 scholarships open to international students "
    "in the next 60 days. Save each one to memory with a match score and, "
    "for the top 2, draft an application and create a deadline reminder."
)
goal = st.text_area("Your goal", value=default_goal, height=110, label_visibility="collapsed")

col_mode, col_run, col_clear = st.columns([1, 1, 1])
mode = col_mode.selectbox("Agent mode", ["guided", "agentic"], help="Guided = structured pipeline (robust). Agentic = free ReAct loop.")
run_clicked = col_run.button("🚀 Run agent", use_container_width=True, type="primary")


# --- Run + render ----------------------------------------------------------
if "last_run" not in st.session_state:
    st.session_state.last_run = None

if run_clicked and goal.strip():
    with st.spinner(f"Agent is reasoning ({mode} mode)…"):
        if mode == "agentic":
            st.session_state.last_run = agent_run(goal.strip())
        else:
            st.session_state.last_run = run_guided(goal.strip())

if st.session_state.last_run:
    r = st.session_state.last_run

    # Status chip
    status_color = {"done": "green", "max_steps": "orange", "error": "red"}.get(r.status, "gray")
    n_steps = len(r.steps) if hasattr(r, "steps") else 0
    st.markdown(
        f"<span style='color:{status_color};font-weight:600'>"
        f"● {r.status.upper()}</span> · {n_steps} steps · mode: {getattr(r, 'phase', 'agentic') if hasattr(r,'phase') else 'agentic'}",
        unsafe_allow_html=True,
    )

    # Live step log — handle both agentic (StepLog) and guided (dict) steps
    if r.steps:
        with st.expander(f"📋 Reasoning trace ({len(r.steps)} steps)", expanded=True):
            for s in r.steps:
                if hasattr(s, "tool"):
                    # agentic StepLog
                    err_html = f"<div class='err'>⚠ {s.error}</div>" if s.error else ""
                    st.markdown(
                        f"""
                        <div class='step-card'>
                          <div><span class='tool'>#{s.step} {s.tool}</span></div>
                          <div style='font-size:0.82rem;color:#555'>{json.dumps(s.args, ensure_ascii=False)[:240]}</div>
                          <div style='font-size:0.82rem;color:#334'>{s.result_preview[:260]}</div>
                          {err_html}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                else:
                    # guided dict step
                    phase = s.get("phase", "?")
                    action = s.get("action", "")
                    data = s.get("data", s.get("queries", ""))
                    data_str = json.dumps(data, ensure_ascii=False, default=str)[:240] if data else ""
                    st.markdown(
                        f"""
                        <div class='step-card'>
                          <div><span class='tool'>{phase}</span></div>
                          <div style='font-size:0.82rem;color:#555'>{action}</div>
                          <div style='font-size:0.82rem;color:#334'>{data_str}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

    # Final answer
    if r.final_answer:
        st.subheader("📋 Final answer")
        st.markdown(f"<div class='answer-box'>{r.final_answer}</div>", unsafe_allow_html=True)
        # Offer the structured saved opportunities as a table too.
        saved = list_opportunities(limit=50)
        if saved:
            st.subheader("🗃️ Opportunities saved this run")
            st.dataframe(
                [
                    {
                        "title": o.get("title", "")[:80],
                        "kind": o.get("kind", ""),
                        "deadline": o.get("deadline", ""),
                        "score": o.get("score", ""),
                        "status": o.get("status", ""),
                        "url": o.get("url", ""),
                    }
                    for o in saved
                ],
                use_container_width=True,
                hide_index=True,
            )

# --- Footer ----------------------------------------------------------------
st.markdown(
    """
    <div class="footer">
      OpportunityScout Agent · Team <strong>ChiaraDev</strong> ·
      AI Agent Hackathon 2026 · Cosmicraft Labs
    </div>
    """,
    unsafe_allow_html=True,
)
