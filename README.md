---
title: OpportunityScout Agent
emoji: 🎯
colorFrom: blue
colorTo: green
sdk: streamlit
sdk_version: "1.40.0"
app_file: app.py
pinned: false
license: mit
---

# OpportunityScout Agent

**AI Agent Hackathon 2026 — Cosmicraft Labs**
**Team: ChiaraDev**

> An autonomous AI agent that discovers, evaluates, and tracks student opportunities — hackathons, scholarships, internships, and call-for-papers — so you never miss a deadline.

---

## What it does

OpportunityScout is an **agentic** system, not a chatbot. Give it a goal in plain English and it autonomously:

1. **Searches** multiple public sources for relevant opportunities
2. **Reads** each listing to extract deadlines, eligibility, and prizes
3. **Evaluates** match against your stored profile, with a confidence score
4. **Saves** every evaluated opportunity to long-term memory
5. **Drafts** a first-pass application for the opportunities worth applying to
6. **Creates** an importable calendar reminder (.ics) for each deadline

The agent decides for itself which tool to call next, in which order, based on what it has learned. No hard-coded workflow.

## Why it is genuinely agentic

| Capability | How it shows |
|---|---|
| Multi-step reasoning | The agent chains 5–12 tool calls per goal, each depending on the previous result |
| Tool selection | 9 tools available; the LLM picks which to call and with what arguments |
| Memory across sessions | SQLite stores profile, opportunities, and decisions — survives restarts |
| Self-correction | Budget guards and deduplication stop loops; failed fetches are skipped, not retried blindly |
| Decision making | Produces a match score (0–100), a verdict, and next actions |

## Architecture

```
User goal (plain English)
        │
        ▼
┌──────────────────────────────┐
│   Agent core (ReAct loop)    │  ← LLM decides next tool call
│   agent/core.py              │
└──────────┬───────────────────┘
           │ OpenAI function-calling protocol
           ▼
┌──────────────────────────────────────────────────────────┐
│  Tools (9)                                               │
│  ├── web_search      HackerNews + arXiv + Wikipedia      │
│  ├── fetch_page      read listing + extract deadlines    │
│  ├── set_profile     store student profile               │
│  ├── get_profile     read student profile                │
│  ├── save_opportunity persist to memory                   │
│  ├── list_opportunities recall past results               │
│  ├── set_decision    record apply / skip / watch          │
│  ├── draft_application generate first-draft application   │
│  └── make_reminder   produce .ics calendar entry          │
└──────────────────────────────────────────────────────────┘
           │
           ▼
┌──────────────────────────────┐
│   LLM backend (pluggable)    │
│   • Ollama (local, default)  │  ← zero API key, zero cost
│   • Pollinations (fallback)  │  ← zero key, cloud-deployable
│   • Any OpenAI-compatible    │  ← user can override
└──────────────────────────────┘
```

## Tech stack

- **Language:** Python 3.12
- **LLM orchestration:** OpenAI Python SDK (function calling / tool use)
- **Frontend:** Streamlit
- **Memory:** SQLite (local, no external DB)
- **Search sources:** HackerNews Algolia API, arXiv API, Wikipedia API (all free, no key)
- **Deployment:** Hugging Face Spaces

## No API keys, no accounts, no cost

OpportunityScout runs on **zero API keys by design**:

- The LLM backend auto-resolves to a local Ollama server if available, otherwise to the Pollinations.ai public endpoint. Neither requires an API key or account.
- All search sources (HackerNews, arXiv, Wikipedia) are public APIs with no authentication.
- Memory is local SQLite — no cloud database, no credentials.

To use your own LLM provider, set `OPENAI_API_KEY` and `OPENAI_BASE_URL` in a `.env` file. This is optional.

## Quick start

```bash
# 1. Clone and enter
git clone <repo-url> && cd opportunityscout

# 2. Create a virtual environment and install
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 3. (Optional) Start a local LLM — zero key, zero cost
ollama pull qwen2.5:7b
ollama serve   # if not already running

# 4. Run the app
streamlit run app.py
```

The app opens at `http://localhost:8501`. Type a goal and watch the agent reason.

## Example goal

> I am an Italian university student skilled in Python, AI/ML and cybersecurity. Find me 3 hackathons and 2 scholarships open to international students in the next 60 days. Save each one to memory with a match score and, for the top 2, draft an application and create a deadline reminder.

## Project structure

```
opportunityscout/
├── app.py                      Streamlit frontend
├── requirements.txt
├── .env.example                template for optional overrides
├── opportunityscout/
│   ├── __init__.py
│   └── llm.py                  pluggable LLM client (Ollama / Pollinations / custom)
├── agent/
│   ├── __init__.py
│   └── core.py                 ReAct loop + tool budget guards
└── tools/
    ├── __init__.py
    ├── web_search.py           multi-source search (HN + arXiv + Wikipedia)
    ├── fetch_page.py           listing reader + deadline extractor
    ├── memory.py               SQLite long-term memory
    ├── draft_application.py    application draft generator
    └── make_reminder.py        .ics calendar entry generator
```

## Demo video

A 3-minute walkthrough is included in the submission. It shows:
1. A fresh profile being inferred from the goal
2. The agent searching multiple sources autonomously
3. Live tool-call trace in the UI
4. Opportunities saved to memory with match scores
5. A generated application draft and .ics reminder

## Limitations and honesty

- Search coverage depends on the public APIs. HackerNews skews toward tech opportunities; arXiv toward academic content. General-purpose web search (Google/Bing) requires an API key and was deliberately excluded to keep the project zero-key.
- Match scores are LLM estimates, not ground truth. The agent states its reasoning for each score.
- The local 7B model is fast and private but less capable than frontier models. For higher-quality reasoning, set `OPENAI_API_KEY` to use GPT-4o-mini or Claude.

## License

MIT — see `LICENSE` if included.

---

*This document was developed with the assistance of generative AI tools for research, structuring, and content generation. Final content has been reviewed and validated by the author. Full compliance with: Reg. (EU) 2024/1689 (AI Act) Art. 50 · Italian Law 132/2025 Art. 13 · EU Code of Practice on AI Transparency (2026) · U.S. AI Labeling Act (S. 4915) · U.S. H.R.8479 · U.S. Executive Order on AI (Dec 2025) · California TFAIA & AB 2013 (eff. Jan 2026).*
