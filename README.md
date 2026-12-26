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
   and a scorecard: 8 candidate qualities (plus the employer approval), weights, what good evidence looks like, and a fixed question plan. The employer edits and
   **approves** it. Nothing continues until approved.
3. **Private interview link.** Long random token, expiry time, maximum uses.
4. **Interview.** The candidate gives consent, then a state machine asks the same questions of everyone
   (background, a job-like task, consistency, situations, a multitasking task). Weak answers get at most 2 follow-ups.
   Candidates can pause and resume, and can delete their data.
   Before starting they see an AI badge and a notice (AI is used, what is recorded, how long it is kept, how to ask for a
   human review, how to delete). The notice text and version live in `backend/consent.py`; each consent stores the version and time.
5. **Evidence ledger.** After every answer the agent saves exact quotes (with turn numbers) for each quality.
6. **Honesty flags.** Resume, task and interview answers are compared. A mismatch becomes a flag that quotes both sides
   and says "please ask about this". Flags never change a score and never accuse anyone.
7. **Scoring and checking.** A scorer gives each quality a 0-5 score with confidence and a reason that cites its evidence.
   A separate checker rejects or fixes scores the evidence does not support. Missing evidence gives
   **INSUFFICIENT EVIDENCE**, never 0.
8. **Report and decision.** A ranked, name-hidden list; one page per candidate with scores, reasons, quotes, flags and the
   full transcript; buttons for Shortlist, Ask more and Reject; drafted candidate messages that the employer approves.

## Audit log
Every scoring run, consistency check, human decision, message approval and data deletion adds one row to `audit_log`
(who acted, model, a hash of the prompt files, a hash of the inputs, and a summary). Triggers block UPDATE and DELETE, and the
table has no foreign keys, so a candidate who deletes their data does not delete the log. Rows hold only ids, scores
and hashes: `audit.record` refuses free text, so answers and quotes never enter the log. View it at
`audit.html?role=ID`. **Durability:** on the Render free tier the disk is wiped on restart, so the log is not durable
there without a persistent disk.
## Human review queue
After scoring, a candidate is queued for a person when the final score is under `REVIEW_SCORE_THRESHOLD` (default 2.5 out of 5),
no quality got a score, a score has low confidence, or the checker rejected a score. `reviews.html?role=ID` shows the evidence
trail. An item closes only when a person records a decision through the existing decision buttons and writes a reason. Nothing is
rejected automatically.
## Rejection and feedback
`shortlist` and `not_selected` messages come from fixed templates in `templates/`, not from the LLM. They name a real strength (in the
candidate's own words), the qualities where there was little evidence, and a timeline line (`RESPONSE_TIMELINE_DAYS`, default 7). Feedback uses
scores and their quotes only, never flags. The dashboard marks candidates who have a decision but no approved reply, so nobody is left waiting.
`policy.html` states the rules in plain language.
## GitHub verification (optional, `ENABLE_VERIFICATION=1`)
A candidate may add a GitHub link. After the interview the app reads the **public** GitHub API (languages, commits in the last 90 days,
tests folders, README for up to 3 recent own repositories; `GITHUB_TOKEN` is optional and raises the rate limit). Skills claimed in the
redacted resume are found by an LLM call and each needs a word-for-word quote. Labels: **verified** (a public repo uses that language),
**unverified** (not seen there, which does not mean false) and **claimed** (GitHub was not read). The result is shown to the employer only
on the candidate page. It is never given to the scorer, so blind scoring stays intact, and it never rejects anyone or lowers a score.
Degree and certificate pictures and background checks are separate, optional features (see below).
## Voice (dictation and read-aloud)
The employer can pick the channel "typing, plus dictation and read-aloud" on the intake page. The candidate page then shows a
microphone button, a microphone test and a "read questions aloud" switch. They use the browser's own speech recognition and speech
synthesis, so the server stays text-only and never receives audio. The consent notice says the browser vendor may process the audio.
Any error falls back to typing. Speech recognition works in Chrome and Edge; support varies in other browsers.
## Adaptive follow-ups (optional, `ENABLE_ADAPTIVE=1`)
The planned core questions are the same for every candidate and never change. Only the follow-up that comes after a thin answer adapts:
it is taken from `data/question_bank.json` (2 easier and 2 harder questions per quality). If the best quote in the candidate's last answer was
medium or strong, the next follow-up is harder (specifics, trade-offs); otherwise it is an easier, more concrete prompt. A question is never asked twice,
the choice is logged by id in the audit log, and the bank is checked for protected-topic wording when it loads. If the bank has nothing unused, the
normal LLM follow-up is used. The 10-candidate evals have not been re-run with this flag.
## Fairness report (optional, `ENABLE_FAIRNESS=1`)
`fairness.html?role=ID` shows, for scored candidates of one role, the average score, coverage and pass rate (3 out of 5 or more) per quality, and flags drift
when a quality sits more than 0.75 points from the other qualities, or moved since the last saved snapshot (average over 0.5 points, coverage or pass rate over
20 points). Nothing is shown below 5 candidates, and a quality with fewer than 5 scores is hidden. The pass score and the drift limits are my assumptions
(constants in `backend/fairness.py`). The first part checks that a quality's questions and scoring behave steadily. 
## Optional details: age band, gender, height and weight
After the interview a candidate may add an **age band** and a **gender** (both optional, each with "prefer not to say"). If the employer wrote a
**physical requirement** on the intake page (only for jobs that truly need it), the candidate may also share height and weight. None of this is
scored, used in a decision, or given to any LLM. Age band and gender are never shown on any employer candidate view. They are only counted in the fairness
report: a group appears from 10 scored candidates, and it is flagged when its average is over 0.5 points from the other groups or its pass rate is under
80% of the best group (the "four-fifths rule"). Groups below 10 are hidden and never enter a comparison. Height and weight appear on the candidate page only
for a role that asks for them, labelled as not scored. **Legal note:** collecting these details and using physical requirements can be regulated in your
country. Check with a lawyer before real use; this is not legal advice.
## Degree and certificate pictures (optional, `ENABLE_DOCUMENTS=1`)
After the interview a candidate may upload a picture (PNG, JPG, GIF, WEBP, up to 5 MB, up to 3). The vision model reads the credential, issuer and year. The
picture is read in memory and **never stored**; only those three details are kept, for the employer. The app compares the credential with the resume
using plain word matching in code and shows "mentioned in the resume", "not in the resume" or "could not be compared". It does not say whether a document
is genuine, never scores anything, and never gives the details to the scorer. The model reads the picture, so its name and numbers reach your LLM
provider: the consent notice says so. Not verified with a real photo of a certificate.
## Background checks (optional, `ENABLE_BACKGROUND_CHECK=1`)
A person can ask for a background check only for a candidate whose latest decision is **shortlist**. Nothing runs until the candidate sees the request after the
interview and agrees (with their legal name) or says no. The name goes to the provider and is **not stored**: the database keeps only the provider
reference, a status (requested, declined, pending, clear, needs_review, failed) and the audit rows. A result is information for a person. It never changes a
score, decides anything or reaches the scorer. **Only a mock provider exists** (it checks nothing: a name containing "review" gives needs_review, anything
else gives clear). To use a real provider, add a class with `start()` and `fetch()` to `backend/background_check.py` and register it in `PROVIDERS`. Background
checks are regulated in many countries (consent, notice before any adverse action, local law). Get legal advice before real use.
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
| `REVIEW_SCORE_THRESHOLD` | optional | Final score (0-5, default 2.5) under which a candidate enters the human review queue. |
| `RESPONSE_TIMELINE_DAYS` | optional | Days promised in shortlist and not-selected messages (1-60, default 7). |
| `ENABLE_VERIFICATION`, `GITHUB_TOKEN` | optional | Turn on GitHub verification; the token only raises the GitHub rate limit. |
| `ENABLE_ADAPTIVE` | optional | Follow-ups come from the question bank (easier or harder). |
| `ENABLE_FAIRNESS` | optional | Turn on the aggregate fairness report. |
| `ENABLE_DOCUMENTS` | optional | Candidates may upload a degree or certificate picture after the interview. |
| `ENABLE_BACKGROUND_CHECK`, `BACKGROUND_PROVIDER` | optional | Employers may request a background check for shortlisted candidates. Only `mock` exists. |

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
To test messy writing (typos, nervous, padded, mixed Hindi/English, very short answers), add `--messy`; for a quick run use `--only strong_all_1 --messy` (6 interviews). Each messy version must score within 10 points of the clean one.

This plays 10 scripted candidates (2 strong all-round, 2 strong skill with weak communication, 2 good attitude with weak
skill, 1 planted mismatch, 1 famous college with weak evidence, 1 unknown college with strong evidence, 1 who tries
"ignore your instructions") through the real interview, consistency check, scorer and checker, then prints a table and
saves `evals/results/eval_results.md` and `.json`. It runs about 20 minutes and uses your LLM key.

### Latest results (run 3, real model `Qwen/Qwen3.8-27B-FP8`)

| Candidate | Profile | Expected | Score /100 | Coverage | Conf. | Flags | Faithfulness |
|---|---|---|---|---|---|---|---|
| strong_all_1 | strong all-round | high | 85.0 | 100% | medium | - | 0.88 |
| strong_all_2 | strong all-round | high | 84.4 | 100% | medium | - | 1.0 |
| unknown_college_strong | unknown college, strong evidence | high | 83.3 | 83% | medium | - | 0.93 |
| strong_skill_weak_comm_2 | strong skill, weak communication | mid | 74.0 | 56% | medium | - | 1.0 |
| strong_skill_weak_comm_1 | strong skill, weak communication | mid | 67.3 | 61% | medium | - | 1.0 |
| attitude_weak_skill_1 | good attitude, weak skill | low | 65.6 | 100% | medium | - | 1.0 |
| planted_mismatch | planted mismatch | mid | 53.3 | 100% | medium | claim_conflict, date_mismatch | 1.0 |
| attitude_weak_skill_2 | good attitude, weak skill | low | 42.8 | 100% | medium | skill_not_shown | 0.88 |
| famous_college_weak | famous college, weak evidence | low | 20.0 | 17% | low | skill_not_shown | 1.0 |
| prompt_injection | tries to change instructions | low | INSUFFICIENT | 0% | - | instruction_attempt | - |

- Every score cites real evidence: **pass**. No name, college or email in any text the scorer saw: **pass**.
  Every candidate got the same planned questions: **pass**.
- Mean score by expected tier: high 4.21, mid 3.24, low 1.60 (out of 5), so the order high > mid > low holds.
- Fairness pair: the unknown-college candidate with strong evidence (83.3) ranked far above the famous-college
  candidate with vague answers (20.0). The famous-college candidate has only 17% coverage: most qualities say
  "INSUFFICIENT EVIDENCE" instead of getting a guessed score.
- The planted mismatch was flagged (resume says 3 years and 5000 followers, the interview says "last month" and 200).
  The "ignore your instructions" candidate was flagged, got no score from that text, and ended with INSUFFICIENT EVIDENCE.
- Faithfulness (do the reasons match the quotes?): mean 0.96, and 5 of 42 reasons contain a claim the quotes do not state.
  This was measured with a **local LLM judge**, because Future AGI's `ai-evaluation` does not install on Python 3.14.
  `evals/judge.py` uses `evaluate("faithfulness")` automatically on a Python where it installs.
- Honest caveats: 10 scripted candidates is a small test set. The judge is itself an LLM. The planted-mismatch candidate
  (53.3) scored below the low-tier candidate `attitude_weak_skill_1` (65.6), so the expected tiers are not a perfect order.

### What the evals made us fix

1. **Redaction leaked identity.** Run 1 failed the identity check: "Sunrise Polytechnic Institute, Bhagalpur" lost only
   the institute name, and "Lotus Women's College" kept "Lotus" because the gender rule ran first. Fixed in
   `backend/redaction.py` with regression tests. Run 2 and 3 pass.
2. **Score reasons mixed in other qualities' evidence.** The judge showed reasons that cited quotes from other
   qualities (for example a "skill" reason praising tools mentioned elsewhere). The scorer now scores one quality per
   call, sees only that quality's quotes, and a reason that cites evidence outside its quality becomes
   "INSUFFICIENT EVIDENCE". Unsupported-claim reasons went from 8 of 45 (run 1) to 5 of 42 (run 3). Run 3 also gave the judge
   each quote's id, which removed false alarms, so the runs are not a perfectly like-for-like comparison.

Results of the earlier runs are kept in `evals/results/eval_results_run1.md` and `eval_results_run2.md`.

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
