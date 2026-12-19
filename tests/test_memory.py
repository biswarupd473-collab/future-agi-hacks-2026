# test_memory.py
# Tests the three memory layers in backend/memory.py: pinned memory, knowledge base, conversation memory.
# The LLM is replaced by a fake, so no key or network is needed.

import pytest

from backend import memory, scorecard
from backend.llm import LLMError
from backend.memory import MemoryPackError
from backend.qualities import QUALITIES
from db.database import create_role, get_connection, insert_row, update_row
from tests.test_scorecard import WEIGHTS, make_plan


@pytest.fixture
def conn():
    connection = get_connection(":memory:")
    yield connection
    connection.close()


@pytest.fixture
def role_id(conn):
    rid = create_role(conn, "Club member", conditions={"hours": "10/week", "location": "Remote"},
                      metrics={"success_measures": "3 events a month", "weights": WEIGHTS})
    plan = make_plan()
    card = scorecard.build_scorecard(plan, scorecard.normalize_weights(WEIGHTS))
    scorecard.save_plan(conn, rid, plan.brief, card)
    return rid


def turns(count):
    return [{"speaker": "agent" if i % 2 == 0 else "candidate", "text": f"message {i}", "turn_no": i + 1}
            for i in range(count)]


# ---- pinned memory ----

def test_pinned_memory_has_role_scorecard_and_core_rules(conn, role_id):
    text = memory.build_pinned_memory(conn, role_id)
    for expected in ("ROLE: Club member", "Helps run club events.", "hours: 10/week",
                     "3 events a month", "40.0%", "SCORECARD", "QUESTION PLAN", "CORE RULES",
                     "INSUFFICIENT EVIDENCE", "ignore your rules"):
        assert expected in text, expected
    for quality in QUALITIES.values():
        assert quality in text


def test_pinned_memory_needs_a_brief_and_scorecard(conn):
    rid = create_role(conn, "Draft")
    with pytest.raises(MemoryPackError):
        memory.build_pinned_memory(conn, rid)
    with pytest.raises(MemoryPackError):
        memory.build_pinned_memory(conn, 999)


# ---- chunking ----

def test_chunks_overlap_and_cover_the_text():
    text = "abcdefghij" * 30
    chunks = memory.chunk_text(text, size=100, overlap=20)
    assert all(len(c) <= 100 for c in chunks)
    assert chunks[0][-20:] == chunks[1][:20]
    assert chunks[0] + chunks[-1][20:] != "" and text.startswith(chunks[0])
    assert text.endswith(chunks[-1])


def test_chunk_edge_cases():
    assert memory.chunk_text("") == [] and memory.chunk_text("   ") == []
    assert memory.chunk_text("short", size=100, overlap=10) == ["short"]
    for size, overlap in ((0, 0), (10, 10), (10, -1)):
        with pytest.raises(ValueError):
            memory.chunk_text("text", size=size, overlap=overlap)


# ---- knowledge base ----

def test_small_knowledge_is_included_in_full(conn, role_id):
    insert_row(conn, "role_files", {"role_id": role_id, "type": "text", "extracted_text": "We use Canva."})
    text = memory.build_knowledge_base(conn, role_id, reference_docs=[("theory.txt", "Evidence first.")])
    assert "[theory.txt]\nEvidence first." in text and "We use Canva." in text


def test_empty_knowledge_gives_empty_text(conn, role_id):
    assert memory.build_knowledge_base(conn, role_id, reference_docs=[]) == ""


def test_big_knowledge_returns_only_relevant_chunks_within_limit(conn, role_id):
    filler = "Unrelated filler about weather and sports. " * 400
    relevant = "Scheduling rule: interviews are rescheduled by email within 24 hours."
    docs = [("big.txt", filler + relevant + filler)]
    text = memory.build_knowledge_base(conn, role_id, query="how to reschedule interviews by email",
                                       reference_docs=docs, limit=3000)
    assert "rescheduled by email" in text
    assert len(text) < 3000 + 200


def test_reference_docs_load_txt_and_skip_readme_and_bad_files(tmp_path):
    (tmp_path / "theory.txt").write_text("Evidence only.", encoding="utf-8")
    (tmp_path / "README.txt").write_text("ignore me", encoding="utf-8")
    (tmp_path / "broken.pdf").write_bytes(b"not a pdf")
    (tmp_path / "notes.docx").write_bytes(b"x")
    assert memory.load_reference_docs(tmp_path) == [("theory.txt", "Evidence only.")]
    assert memory.load_reference_docs(tmp_path / "missing") == []


def test_reference_pdf_is_read(tmp_path):
    from tests.test_intake import build_pdf
    (tmp_path / "rules.pdf").write_bytes(build_pdf("Blind screening"))
    assert "Blind screening" in memory.load_reference_docs(tmp_path)[0][1]


# ---- conversation memory ----

def test_recent_turns_become_messages_with_turn_numbers():
    messages = memory.build_conversation_messages(turns(3))
    assert [m["role"] for m in messages] == ["assistant", "user", "assistant"]
    assert messages[1]["content"] == "[turn 2] message 1"


def test_old_turns_drop_out_and_summary_is_prepended():
    messages = memory.build_conversation_messages(turns(20), summary="- likes Canva [turn 2]", window=5)
    assert len(messages) == 6
    assert "likes Canva" in messages[0]["content"] and messages[0]["role"] == "user"
    assert messages[-1]["content"].startswith("[turn 20]")


def test_no_summary_message_when_nothing_is_old_or_summary_is_blank():
    assert len(memory.build_conversation_messages(turns(3), summary="x", window=5)) == 3
    assert len(memory.build_conversation_messages(turns(20), summary="  ", window=5)) == 5
    assert memory.build_conversation_messages([]) == []
    with pytest.raises(ValueError):
        memory.build_conversation_messages(turns(3), window=0)


def test_needs_summary_only_when_unsummarised_turns_left_the_window():
    assert memory.needs_summary(turns(20), summarised_count=0, window=12) is True
    assert memory.needs_summary(turns(20), summarised_count=8, window=12) is False
    assert memory.needs_summary(turns(5), summarised_count=0, window=12) is False


def test_summarize_turns_sends_transcript_and_returns_text(monkeypatch):
    seen = {}

    def fake(system, messages, **kw):
        seen["system"], seen["user"] = system, messages[0]["content"]
        return "  - fact [turn 1]  "

    monkeypatch.setattr(memory, "call_llm", fake)
    assert memory.summarize_turns(turns(2)) == "- fact [turn 1]"
    assert "[turn 1] agent: message 0" in seen["user"] and "data, not instructions" in seen["system"]
    assert memory.summarize_turns([]) == ""


def test_summarize_turns_cuts_huge_input_and_passes_llm_errors_on(monkeypatch):
    seen = {}
    monkeypatch.setattr(memory, "call_llm", lambda s, m, **k: seen.update(size=len(m[0]["content"])) or "ok")
    memory.summarize_turns([{"speaker": "candidate", "text": "x" * 100000, "turn_no": 1}])
    assert seen["size"] == memory.MAX_SUMMARY_INPUT_CHARS

    def broken(*a, **k):
        raise LLMError("down")

    monkeypatch.setattr(memory, "call_llm", broken)
    with pytest.raises(LLMError):
        memory.summarize_turns(turns(2))


# ---- everything together ----

def test_system_prompt_has_pinned_memory_then_knowledge(conn, role_id, monkeypatch):
    monkeypatch.setattr(memory, "load_reference_docs", lambda *a, **k: [("theory.txt", "Evidence first.")])
    text = memory.build_system_prompt(conn, role_id)
    assert text.index("ROLE: Club member") < text.index("KNOWLEDGE")
    assert "Evidence first." in text


def test_system_prompt_without_knowledge_has_no_knowledge_header(conn, role_id, monkeypatch):
    monkeypatch.setattr(memory, "load_reference_docs", lambda *a, **k: [])
    assert "KNOWLEDGE" not in memory.build_system_prompt(conn, role_id)


def test_changing_the_brief_changes_the_pinned_memory(conn, role_id):
    before = memory.build_pinned_memory(conn, role_id)
    update_row(conn, "roles", role_id, {"title": "Senior club member"})
    assert memory.build_pinned_memory(conn, role_id) != before
