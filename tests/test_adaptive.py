# test_adaptive.py
# Tests adaptive follow-ups: the question bank, the depth rule, the pick order, and the interview wiring behind
# ENABLE_ADAPTIVE. It exists to prove that only follow-up depth adapts, never the core questions, and that
# the bank cannot contain protected-topic wording.
import copy
import json

import pytest

from backend import adaptive, interview
from backend.qualities import CANDIDATE_QUALITIES
from db.database import list_rows
# Shared interview fixtures: in-memory db, approved role, link, fake evidence extractor, test client.
from tests.test_interview import GOOD, answer, client, conn, fake_llm, role_id, scored, start, token  # noqa: F401


@pytest.fixture(scope="module")
def bank():
    return adaptive.load_bank()


# ---- the bank ----
def test_shipped_bank_is_valid_and_covers_every_quality_and_level(bank):
    for quality in CANDIDATE_QUALITIES:
        for level in adaptive.LEVELS:
            assert len(bank["followups"][quality][level]) >= 2, (quality, level)


def test_every_bank_question_is_short_unique_and_fair(bank):
    ids, texts = [], []
    for levels in bank["followups"].values():
        for items in levels.values():
            for item in items:
                ids.append(item["id"])
                texts.append(item["text"])
    assert len(ids) == len(set(ids)) and len(texts) == len(set(texts))
    assert all(t.endswith("?") or t.endswith(".") for t in texts) and max(len(t) for t in texts) <= 300
    assert not [t for t in texts if adaptive.BANNED_TERMS.search(t)]


def test_bank_never_asks_in_an_accusing_way(bank):
    import re
    accusing = re.compile(r"\b(lie|lying|fake|dishonest|fraud|cheat)\w*\b", re.IGNORECASE)
    assert not [i["text"] for q in bank["followups"].values() for items in q.values() for i in items
                if accusing.search(i["text"])]


@pytest.mark.parametrize("change", [
    lambda b: b["followups"]["skill"].pop("harder"),
    lambda b: b["followups"].pop("calm"),
    lambda b: b["followups"]["skill"]["easier"].append({"id": "skill-h1", "text": "Duplicate id?"}),
    lambda b: b["followups"]["skill"]["easier"][0].update(text="How old are you?"),
    lambda b: b["followups"]["skill"]["easier"][0].update(text="Which college did you attend? " + "x" * 300),
    lambda b: b["followups"]["skill"]["easier"][0].update(text="  "),
    lambda b: b["followups"]["skill"]["easier"][0].pop("id")])
def test_a_bad_bank_is_refused(bank, change):
    broken = copy.deepcopy(bank)
    change(broken)
    with pytest.raises(ValueError):
        adaptive.validate_bank(broken)


def test_missing_bank_file_raises_oserror(tmp_path):
    with pytest.raises(OSError):
        adaptive.load_bank(tmp_path / "nope.json")


# ---- the depth rule ----
@pytest.mark.parametrize("strengths,level", [
    ([], "easier"), (["weak"], "easier"), (["weak", "weak"], "easier"),
    (["medium"], "harder"), (["weak", "strong"], "harder"), (["strong"], "harder"), (["unknown"], "easier")])
def test_depth_follows_the_best_quote_of_the_last_answer(strengths, level):
    assert adaptive.choose_level(strengths) == level


# ---- picking ----
def test_pick_is_deterministic_and_matches_the_depth(bank):
    first = adaptive.pick_followup("skill", [], [], bank)
    assert first == adaptive.pick_followup("skill", [], [], bank)
    assert first["id"] == "skill-e1" and first["level"] == "easier"
    assert adaptive.pick_followup("skill", ["strong"], [], bank)["id"] == "skill-h1"


def test_pick_skips_questions_already_asked(bank):
    assert adaptive.pick_followup("skill", [], ["skill-e1"], bank)["id"] == "skill-e2"


def test_pick_switches_depth_when_one_level_is_used_up(bank):
    asked = ["skill-e1", "skill-e2"]
    picked = adaptive.pick_followup("skill", [], asked, bank)
    assert picked["level"] == "harder" and picked["id"] == "skill-h1"


def test_pick_gives_none_when_everything_was_asked_or_quality_unknown(bank):
    every = [i["id"] for items in bank["followups"]["skill"].values() for i in items]
    assert adaptive.pick_followup("skill", [], every, bank) is None
    assert adaptive.pick_followup("not_a_quality", [], [], bank) is None


def test_pick_gives_none_when_the_bank_cannot_be_loaded(monkeypatch):
    def broken():
        raise ValueError("bad")
    monkeypatch.setattr(adaptive, "load_bank", broken)
    assert adaptive.pick_followup("skill", [], []) is None


def test_flag_values(monkeypatch):
    monkeypatch.delenv("ENABLE_ADAPTIVE", raising=False)
    assert adaptive.enabled() is False
    monkeypatch.setenv("ENABLE_ADAPTIVE", "true")
    assert adaptive.enabled() is True
    monkeypatch.setenv("ENABLE_ADAPTIVE", "off")
    assert adaptive.enabled() is False


# ---- the interview ----
def second_question(client, token, text="vague answer"):
    key = start(client, token)["session_key"]
    return answer(client, token, key, text).json()["question"]


def test_flag_off_uses_the_normal_followup(client, token, monkeypatch):
    monkeypatch.delenv("ENABLE_ADAPTIVE", raising=False)
    assert second_question(client, token) == "Can you tell me more?"


def test_flag_on_thin_answer_gets_the_easier_bank_question(client, conn, token, monkeypatch):
    monkeypatch.setenv("ENABLE_ADAPTIVE", "1")
    assert second_question(client, token) == "Can you tell me about one thing you have done that is close to this work, and what your part in it was?"
    row = [r for r in list_rows(conn, "audit_log") if r["action"] == "followup_selected"][0]
    assert json.loads(row["output_json"]) == {"bank_id": "experience-e1", "level": "easier", "quality": "experience"}


def test_flag_on_fluent_but_off_target_answer_gets_the_harder_question(client, token, monkeypatch):
    monkeypatch.setenv("ENABLE_ADAPTIVE", "1")
    monkeypatch.setattr(interview, "extract_evidence", lambda plan, state, q, a: [
        {"quality": "communication", "quote": a, "strength": "strong"}])
    assert second_question(client, token, "I explained the whole plan clearly to the team") == \
        "Think of your most relevant piece of work. What was the result, and how did you know it worked?"


def test_second_followup_is_a_different_question(client, token, monkeypatch):
    monkeypatch.setenv("ENABLE_ADAPTIVE", "1")
    key = start(client, token)["session_key"]
    first = answer(client, token, key, "vague one").json()["question"]
    second = answer(client, token, key, "vague two").json()["question"]
    assert first != second and second.startswith("What is one skill you learned")


def test_followups_stop_after_the_limit_as_before(client, token, monkeypatch):
    monkeypatch.setenv("ENABLE_ADAPTIVE", "1")
    key = start(client, token)["session_key"]
    for _ in range(interview.MAX_FOLLOWUPS_PER_STATE):
        result = answer(client, token, key, "vague").json()
    after = answer(client, token, key, "vague").json()
    assert after["state"] == "SKILL_TASK" and result["state"] == "BACKGROUND"


def test_empty_bank_falls_back_to_the_normal_followup(client, token, monkeypatch):
    monkeypatch.setenv("ENABLE_ADAPTIVE", "1")
    monkeypatch.setattr(adaptive, "load_bank", lambda: (_ for _ in ()).throw(ValueError("bad")))
    assert second_question(client, token) == "Can you tell me more?"


def test_core_questions_are_identical_with_and_without_the_flag(client, token, monkeypatch):
    def run(flag):
        monkeypatch.setenv("ENABLE_ADAPTIVE", flag)
        key = start(client, token)["session_key"]
        return [answer(client, token, key, GOOD).json()["question"] for _ in interview.INTERVIEW_STATES[:-1]]
    assert run("0") == run("1")


def test_good_evidence_still_means_no_followup_with_the_flag(client, token, monkeypatch):
    monkeypatch.setenv("ENABLE_ADAPTIVE", "1")
    assert second_question(client, token, GOOD).startswith("Question for SKILL_TASK")
