# AI Hiring Agent

Future AGI Hacks 2026, Track 03 (Hiring and people).

An employer gives a job description, pictures and metrics. The agent builds a
role brief and scorecard, then interviews candidates through a private link,
collects evidence for each quality, and explains every score. The human
employer makes the final decision.

The README is a skeleton. Sections still to write: how it works, how the agent
avoids hallucination, where to see traces and evals.

## Setup

```
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

## Run

```
uvicorn backend.main:app --reload
```

Open http://127.0.0.1:8000/health. It should show `{"status":"ok"}`.

## Test

```
python -m pytest
```
