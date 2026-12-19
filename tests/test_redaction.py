# test_redaction.py
# Tests blind screening: what is removed, what must stay, and that the scorer only gets the redacted copy.
# Uses sample text only; no network or LLM.

import pytest

from backend.redaction import get_scoring_text, redact, save_candidate_text
from db.database import create_role, get_connection, get_row, insert_row

RESUME = """Priya Sharma
Email: priya.sharma@example.com | Phone: +91 98765 43210
LinkedIn: https://www.linkedin.com/in/priyasharma
Age: 22, female. She studied at Indian Institute of Technology Delhi.
I managed the club Instagram and grew followers by 40%. I know Canva and MS Excel.
"""


@pytest.fixture
def conn():
    connection = get_connection(":memory:")
    yield connection
    connection.close()


def test_name_college_and_contact_details_are_removed():
    out = redact(RESUME).text
    for secret in ("Priya", "Sharma", "example.com", "98765", "linkedin", "Institute of Technology", "Delhi"):
        assert secret not in out, secret
    assert "[NAME]" in out and "[EMAIL]" in out and "[PHONE]" in out and "[COLLEGE]" in out


def test_age_and_gender_words_are_removed():
    out = redact("Age: 22, female. She is 23 years old. He said his plan worked. Mr Rao agreed.").text
    for word in ("22", "23", "female", "She", "He ", "his", "Mr "):
        assert word not in out, word
    assert "[AGE]" in out and "[GENDER]" in out


def test_skills_and_achievements_are_kept():
    out = redact(RESUME).text
    for kept in ("Instagram", "40%", "Canva", "MS Excel", "managed the club"):
        assert kept in out, kept


def test_ms_excel_is_not_mistaken_for_a_title():
    assert "MS Excel" in redact("I use MS Excel daily and MS Word.").text


@pytest.mark.parametrize("college", [
    "I studied at Xavier College.", "University of Delhi was great.", "I did my BTech at IIT Bombay.",
    "Graduated from Stanford University in 2020.", "Went to BITS Pilani."])
def test_college_names_are_removed(college):
    out = redact(college).text
    assert "[COLLEGE]" in out
    for word in ("Xavier", "Delhi", "Bombay", "Stanford", "Pilani"):
        assert word not in out


def test_known_name_and_college_are_removed_even_without_patterns():
    out = redact("Ravi worked with Sunrise Tech Society. Contact Ravi.", known_names=["Ravi"],
                 known_colleges=["Sunrise Tech Society"]).text
    assert "Ravi" not in out and "Sunrise" not in out


def test_name_given_in_a_sentence_is_removed():
    out = redact("Hello, my name is Arjun Mehta and I like design.").text
    assert "Arjun" not in out and "Mehta" not in out and "like design" in out


def test_photo_references_and_links_are_removed():
    out = redact("See my photo ![me](me.jpg) and https://example.com/me and my selfie.").text
    assert "me.jpg" not in out and "selfie" not in out and "example.com" not in out


def test_counts_report_kinds_but_never_values():
    result = redact(RESUME)
    assert result.counts["email"] == 1 and result.counts["phone"] == 1
    assert "priya" not in str(result.counts).lower()


def test_redacting_twice_changes_nothing():
    once = redact(RESUME).text
    assert redact(once).text == once


@pytest.mark.parametrize("text", ["", "   ", None])
def test_empty_input_is_safe(text):
    assert redact(text).text.strip() == ""


def test_very_long_text_is_handled():
    out = redact(("I built a tool. " * 20000) + "Mail me: a@b.com").text
    assert "a@b.com" not in out and len(out) > 100000


def test_text_in_other_scripts_is_kept():
    assert "\u0986\u09ae\u09bf" in redact("\u0986\u09ae\u09bf Canva \u099c\u09be\u09a8\u09bf").text


# ---- storage: the scorer only gets the redacted copy ----

def make_candidate(conn):
    return insert_row(conn, "candidates", {"role_id": create_role(conn, "Intern")})


def test_original_and_redacted_are_stored_separately(conn):
    cid = make_candidate(conn)
    save_candidate_text(conn, cid, RESUME)
    row = get_row(conn, "candidates", cid)
    assert "Priya" in row["original_text"] and "Priya" not in row["redacted_text"]


def test_scoring_text_is_the_redacted_copy_only(conn):
    cid = make_candidate(conn)
    save_candidate_text(conn, cid, RESUME)
    text = get_scoring_text(conn, cid)
    assert "Priya" not in text and "Institute of Technology" not in text and "Canva" in text


def test_scoring_text_never_falls_back_to_original(conn):
    cid = make_candidate(conn)
    conn.execute("UPDATE candidates SET original_text = ? WHERE id = ?", ("Priya Sharma secret", cid))
    assert get_scoring_text(conn, cid) == ""


def test_unknown_candidate_is_an_error(conn):
    with pytest.raises(ValueError):
        save_candidate_text(conn, 999, "x")
    with pytest.raises(ValueError):
        get_scoring_text(conn, 999)


def test_college_names_containing_gender_words_are_fully_removed():
    """Regression: "Lotus Women's College" used to become "Lotus [GENDER]'s College" and leak "Lotus"."""
    out = redact("Lotus Women's College, B.A. English. Also Boys' High School.").text
    assert "Lotus" not in out and "Women" not in out and "[COLLEGE]" in out


@pytest.mark.parametrize("text,gone,kept", [
    ("Sunrise Polytechnic Institute, Bhagalpur, Diploma in Electronics", "Bhagalpur", "Diploma in Electronics"),
    ("Xavier College, Pune. I ran the club page.", "Pune", "I ran the club page"),
    ("Lotus Women's College, B.A. English", "Lotus", "B.A. English"),
    ("Hillview Institute of Technology, Diploma in Design", "Hillview", "Diploma in Design"),
])
def test_a_place_name_after_a_college_is_removed_but_the_degree_stays(text, gone, kept):
    """Regression found by the evals: "Sunrise Polytechnic Institute, Bhagalpur" left "Bhagalpur" behind."""
    out = redact(text).text
    assert gone not in out and kept in out and "[COLLEGE]" in out
