# AI Hiring Agent

**Future AGI Hacks 2026, Track 03: Hiring and people.**

Small teams and clubs hire by reading resumes and guessing. A resume shows what a person *claims*, not what they can *do*.
This agent learns what the employer needs, interviews every candidate through one private link, collects **evidence**
for each quality, and explains every score. **A person makes every final decision.**

## What it does

1. **Employer intake.** The employer types the job details and success measures, uploads pictures of job notes
   (read by a vision model), PDFs or text, and says how much each quality matters. If something important is missing,
   the agent asks questions instead of guessing.
2. **Brief and scorecard.** The agent writes a plain-language role brief (listing what it could not find as "unknowns")
   and a scorecard: 7 qualities, weights, what good evidence looks like, and a fixed question plan. The employer edits and
   **approves** it. Nothing continues until approved.
3. **Private interview link.** Long random token, expiry time, maximum uses.
4. **Interview.** The candidate gives consent, then a state machine asks the same questions of everyone
   (background, a job-like task, consistency, situations, a multitasking task). Weak answers get at most 2 follow-ups.
   Candidates can pause and resume, and can delete their data.
5. **Evidence ledger.** After every answer the agent saves exact quotes (with turn numbers) for each quality.
6. **Honesty flags.** Resume, task and interview answers are compared. A mismatch becomes a flag that quotes both sides
   and says "please ask about this". Flags never change a score and never accuse anyone.
7. **Scoring and checking.** A scorer gives each quality a 0-5 score with confidence and a reason that cites its evidence.
   A separate checker rejects or fixes scores the evidence does not support. Missing evidence gives
   **INSUFFICIENT EVIDENCE**, never 0.
8. **Report and decision.** A ranked, name-hidden list; one page per candidate with scores, reasons, quotes, flags and the
   full transcript; buttons for Shortlist, Ask more and Reject; drafted candidate messages that the employer approves.

## How the agent avoids hallucinating

The agent never scores from impressions. Every score must cite quotes that the candidate actually wrote, and the code
checks that, instead of trusting the model. Evidence quotes are accepted only if they appear word for word in the
candidate's answer. Scores are made one quality at a time, from that quality's quotes alone. A score with no valid
citation, or whose explanation points to evidence from another quality, becomes "INSUFFICIENT EVIDENCE". Confidence is
capped when the evidence is thin (one quote, or only weak quotes). A second, separate checker call then rejects or
adjusts scores the quotes do not support. Flags need real quotes from both sides or they are dropped. Text from
candidates and uploaded files is treated as data, never as instructions, and attempts to change the rules are flagged
for the employer. Everything the scorer sees is redacted first (name, email, phone, age, gender words, college,
photo references), so scoring is blind. The evals in `evals/` measure all of this on 10 scripted candidates.

## Stack

Python 3.14, FastAPI, SQLite, plain HTML/JS pages, the `openai` Python package pointed at any OpenAI-style API
(tested with Superlinked, model `Qwen/Qwen3.8-27B-FP8`), `pypdf`, `pydantic`. Optional Future AGI tracing
(`traceAI-openai`). Python 3.11+ should work; only 3.14 has been tested.

## Setup

```
python -m venv .venv
.venv\Scripts\Activate.ps1          # Windows PowerShell (on Mac/Linux: source .venv/bin/activate)
pip install -r requirements.txt
copy .env.example .env              # then edit .env
```

Settings in `.env` (names only here, never commit real values):

| Name | Needed | What it is |
|---|---|---|
| `LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL` | yes | Any provider with an OpenAI-style `/chat/completions` API. The model must accept images if you upload pictures. |
| `EMPLOYER_TOKEN` | for any non-local use | Password for employer pages and APIs. Without it, only requests from this machine are allowed. |
| `FI_API_KEY`, `FI_SECRET_KEY` | optional | Future AGI tracing. Tracing turns on only when both are set. |
| `FI_PROJECT_NAME`, `FI_TRACING=off` | optional | Name the trace project, or force tracing off. |
| `DEMO_MODE=1` | optional | Start from the seeded demo database (see below). |
| `HIRING_DB_PATH` | optional | Database file (default `db/hiring.db`). |

## Run

```
uvicorn backend.main:app --reload
```

Open <http://127.0.0.1:8000/app/index.html>. Employer pages: `intake.html`, `brief.html?role=ID`, `dashboard.html?role=ID`,
`candidate.html?role=ID&candidate=ID`. Candidates only use the link the employer shares.

## Test

```
python -m pytest
```

All tests use fake LLM replies, so they need no key. See `workflow.txt` for the file map, the API list and the data flow.

## Evals

```
python -m evals.run_evals --db evals\results\my_run.db
```

This plays 10 scripted candidates (2 strong all-round, 2 strong skill with weak communication, 2 good attitude with weak
skill, 1 planted mismatch, 1 famous college with weak evidence, 1 unknown college with strong evidence, 1 who tries
"ignore your instructions") through the real interview, consistency check, scorer and checker, then prints a table and
saves `evals/results/eval_results.md` and `.json`. It runs about 20 minutes and uses your LLM key.

<!-- EVAL RESULTS -->

## Tracing (Future AGI)

Set `FI_API_KEY` and `FI_SECRET_KEY` (dashboard: Build, then Keys, then Add API Key) and start the server or the evals.
Every LLM call is traced through `traceAI-openai`, and the steps are named: `generate_brief`, `read_picture`,
`interview_turn`, `extract_evidence`, `make_followup`, `summarize_turns`, `consistency_check`, `scorer`, `checker`,
`draft_message`. `python -m evals.run_evals` wraps a whole run in one trace (`eval_run` > `interview_run` >
`process_candidate`). Open your project in the Future AGI dashboard to see the steps. Tracing has not been verified
against a live Future AGI account, because account access was not available while building.

## Demo mode and deployment

`demo/demo.db` is the database of a real run of the evals (10 scripted candidates with real scores and flags). With
`DEMO_MODE=1` and no existing database, the app starts from a copy of it, so the dashboard always has data. The live
interview still runs for real.

`render.yaml` describes a free Render web service (secrets are entered in the Render dashboard, and Render generates
`EMPLOYER_TOKEN`). This file has not been tested on a real host. Free hosts use temporary disks, so real roles and
candidates are lost on restart; use a paid disk or another database for real use.

## Limits (please read)

- Redaction is pattern based. It can miss an unusual name or college, and it can remove harmless words. Check the
  evals' identity check after changing it.
- Honesty and mindset cannot be measured perfectly. The agent shows evidence and confidence and never claims to detect lies.
- A candidate could use another AI to answer. Short live questions and follow-ups make this harder but do not stop it.
- The app drafts messages but never sends them. The employer copies approved text.
- No rate limiting. Do not expose the candidate link beyond the people you invite without adding it.
- Quality of scoring depends on the model you configure.
