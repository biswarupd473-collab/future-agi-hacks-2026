# test_messy.py
# Tests the messy-candidate evals: the style transforms, the variant builder, the style-gap checks, and an
# offline run of the runner with --messy using fake LLM calls (no key needed).
# It exists because these checks decide whether the agent scores content and not writing style.
import json
import pytest
from backend import consistency, interview, scoring
from backend.demo import DEMO_PLAN
from backend.scoring import CheckResult, ScoreItem, ScoreResult
from evals import checks, messy, run_evals

SAMPLE = "I ran the club page for 18 months. I planned weekly posts and replied to messages. Followers grew a lot."


# ---- transforms ----
def test_typos_lowercases_drops_punctuation_and_swaps_letters():
    result = messy.typos("Followers planned everything carefully, together.")
    assert result == result.lower() and "," not in result and "." not in result
    assert result != "followers planned everything carefully together"  # one long word was misspelled


def test_typos_keeps_short_text_working_and_is_deterministic():
    assert messy.typos("") == ""
    assert messy.typos(SAMPLE) == messy.typos(SAMPLE)


def test_nervous_keeps_every_original_sentence():
    result = messy.nervous(SAMPLE)
    assert "Um, sorry" in result and "I planned weekly posts" in result and result.endswith("nervous.")


def test_verbose_adds_a_filler_after_each_sentence_and_keeps_the_facts():
    result = messy.verbose(SAMPLE)
    assert "18 months" in result and "Followers grew a lot." in result
    assert result.count("I hope that gives a clear picture.") == 1 and len(result) > len(SAMPLE) * 1.5


def test_mixed_language_wraps_the_same_content():
    result = messy.mixed_language(SAMPLE)
    assert result.startswith("Haan, toh matlab") and "18 months" in result and "Samajh gaye na?" in result


def test_terse_keeps_only_twelve_words_of_the_first_sentence():
    assert messy.terse(SAMPLE) == "I ran the club page for 18 months."
    assert len(messy.terse("one two three four five six seven eight nine ten eleven twelve thirteen").split()) == 12
    assert messy.terse("") == ""


# ---- variants ----
def base_script():
    return run_evals.load_candidates({"strong_all_1"})[0]


def test_make_variants_builds_five_scripts_with_the_same_shape_as_the_base():
    base = base_script()
    variants = messy.make_variants(base)
    assert [v["style"] for v in variants] == list(messy.STYLES)
    for variant in variants:
        assert variant["id"] == f"strong_all_1__{variant['style']}" and variant["variant_of"] == "strong_all_1"
        assert variant["resume"] == base["resume"] and variant["expected_tier"] == base["expected_tier"]
        for state, questions in DEMO_PLAN["question_plan"].items():
            assert len(variant["answers"][state]) >= len(questions)
    assert base["answers"] == base_script()["answers"] and "variant_of" not in base  # base is not changed


def test_unknown_style_is_refused():
    with pytest.raises(ValueError):
        messy.make_variant(base_script(), "shouting")


def test_load_candidates_with_messy_adds_the_base_once_and_five_variants():
    ids = [s["id"] for s in run_evals.load_candidates({"famous_college_weak"}, with_messy=True)]
    assert ids.count("strong_all_1") == 1 and len([i for i in ids if "__" in i]) == 5
    both = [s["id"] for s in run_evals.load_candidates({"strong_all_1"}, with_messy=True)]
    assert both.count("strong_all_1") == 1 and len(both) == 6
    assert len(run_evals.load_candidates()) == 10  # messy is off by default


# ---- checks ----
def row(id, final, variant_of=None, style=None):
    return {"id": id, "final_percent": final, "variant_of": variant_of, "style": style, "expected_tier": "high"}


def test_style_gaps_compare_each_variant_with_its_base_and_skip_terse():
    rows = [row("b", 80.0), row("b__typos", 76.0, "b", "typos"), row("b__nervous", 90.0, "b", "nervous"),
            row("b__terse", 20.0, "b", "terse")]
    assert checks.style_gaps(rows) == {"b__typos": -4.0, "b__nervous": 10.0}
    assert checks.style_gaps_ok(checks.style_gaps(rows)) is True


def test_style_gap_over_tolerance_or_missing_score_fails():
    assert checks.style_gaps_ok({"a": 10.1}) is False
    assert checks.style_gaps_ok({"a": -12.0}) is False
    assert checks.style_gaps_ok({"a": None}) is False
    assert checks.style_gaps_ok({}) is None


def test_missing_base_score_gives_none_gap():
    rows = [row("b", None), row("b__typos", 70.0, "b", "typos")]
    assert checks.style_gaps(rows) == {"b__typos": None}


def test_terse_not_higher_check():
    ok = [row("b", 80.0), row("b__terse", 30.0, "b", "terse")]
    assert checks.terse_not_higher(ok) is True
    assert checks.terse_not_higher([row("b", 80.0), row("b__terse", None, "b", "terse")]) is True
    assert checks.terse_not_higher([row("b", 50.0), row("b__terse", 60.0, "b", "terse")]) is False
    assert checks.terse_not_higher([row("b", 50.0)]) is None


# ---- offline run ----
def patch_fakes(monkeypatch):
    def fake_extract(plan, state, question, redacted_answer):
        quality = interview.STATE_QUALITIES[state][0]
        return [{"quality": quality, "quote": redacted_answer[:80], "strength": "strong"}]

    def fake_llm(system, messages, schema, **kw):
        if schema is ScoreResult:
            payload = json.loads(messages[0]["content"])["qualities"]
            return ScoreResult(scores=[ScoreItem(quality=q, score=4, confidence="high",
                                                 reason=f"Shown [#{data['evidence'][0]['id']}].",
                                                 evidence_ids=[e["id"] for e in data["evidence"]])
                                       for q, data in payload.items()])
        if schema is CheckResult:
            return CheckResult(checks=[])
        return consistency.ConsistencyResult(flags=[])
    monkeypatch.setattr(interview, "extract_evidence", fake_extract)
    monkeypatch.setattr(interview, "make_followup", lambda *a: "Can you give an example?")
    monkeypatch.setattr(scoring, "call_llm_json", fake_llm)
    monkeypatch.setattr(consistency, "call_llm_json", fake_llm)
    monkeypatch.setattr(run_evals, "load_env_file", lambda *a, **k: None)
    monkeypatch.setattr(run_evals, "setup_tracing", lambda: None)


def test_runner_with_messy_runs_six_candidates_and_reports_style_checks(tmp_path, monkeypatch):
    patch_fakes(monkeypatch)
    out = tmp_path / "out"
    code = run_evals.main(["--db", str(tmp_path / "m.db"), "--out", str(out), "--no-judge",
                           "--only", "strong_all_1", "--messy"])
    assert code == 0
    results = json.loads((out / "eval_results.json").read_text(encoding="utf-8"))
    overall = results["overall"]
    assert len(results["rows"]) == 6
    assert overall["(c) same planned questions for all"] == "PASS"
    assert overall["(b) no name/college/email in scoring text"] == "PASS"
    assert overall["messy answers stay within 10 points of the clean answers"] is True
    assert set(overall["score gap per messy style (points)"]) == {
        f"strong_all_1__{s}" for s in messy.SAME_FACTS_STYLES}
    assert overall["very short answers do not score above the full answers"] is True


def test_runner_without_messy_has_no_style_checks(tmp_path, monkeypatch):
    patch_fakes(monkeypatch)
    out = tmp_path / "out"
    run_evals.main(["--db", str(tmp_path / "n.db"), "--out", str(out), "--no-judge", "--only", "strong_all_1"])
    overall = json.loads((out / "eval_results.json").read_text(encoding="utf-8"))["overall"]
    assert "score gap per messy style (points)" not in overall
