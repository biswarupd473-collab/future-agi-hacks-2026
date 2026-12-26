# messy.py
# Builds "messy" versions of a clean scripted candidate: typos, a nervous tone, padding, mixed Hindi and
# English, and very short answers. The facts stay the same, only the style changes.
# It exists to test that the agent scores what a person shows, not how neatly they write.
import re

STYLES = ("typos", "nervous", "verbose", "mixed_language", "terse")
# Styles that keep the same facts, so their score should stay close to the clean version.
SAME_FACTS_STYLES = ("typos", "nervous", "verbose", "mixed_language")

FILLERS = ["This is something I care about a lot.", "I hope that gives a clear picture.",
           "I could say more but I will try to keep it organised."]
SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def typos(text: str) -> str:
    """Lowercase, drop punctuation and swap two middle letters in every third long word (deterministic)."""
    words = re.sub(r"[.,;:!?\"]", "", text.lower()).split()
    out, long_seen = [], 0
    for word in words:
        if len(word) > 5 and word.isalpha():
            long_seen += 1
            if long_seen % 3 == 0:
                mid = len(word) // 2
                word = word[:mid - 1] + word[mid] + word[mid - 1] + word[mid + 1:]
        out.append(word)
    return " ".join(out)


def nervous(text: str) -> str:
    """Add hesitation and apologies around the same content."""
    return ("Um, sorry, I am not sure if this is what you want, but I will try. " +
            text.replace(". ", ". Um, ") + " Sorry, I hope that makes sense, I am a bit nervous.")


def verbose(text: str) -> str:
    """Add a content-free sentence after every sentence."""
    parts = SENTENCE_END.split(text.strip())
    padded = []
    for number, part in enumerate(parts):
        padded += [part, FILLERS[number % len(FILLERS)]]
    return " ".join(padded)


def mixed_language(text: str) -> str:
    """Sprinkle common Hindi filler words (written in English letters) around the same content."""
    return "Haan, toh matlab " + text.replace(". ", ". Toh, ") + " Samajh gaye na?"


def terse(text: str) -> str:
    """Keep only the first sentence, cut to 12 words."""
    first = SENTENCE_END.split(text.strip())[0]
    return " ".join(first.split()[:12])


TRANSFORMS = {"typos": typos, "nervous": nervous, "verbose": verbose,
              "mixed_language": mixed_language, "terse": terse}


def make_variant(base: dict, style: str) -> dict:
    """Copy a scripted candidate with every answer (and the follow-up elaboration) rewritten in one style.
    Input: a script dict like those in test_candidates.json, and a style from STYLES.
    Output: a new script with id "<base id>__<style>", variant_of and style set. The resume is kept as is.
    Errors: ValueError for an unknown style.
    """
    if style not in TRANSFORMS:
        raise ValueError(f"Unknown style: {style}")
    change = TRANSFORMS[style]
    return {
        **base,
        "id": f"{base['id']}__{style}",
        "profile": f"{base['profile']} ({style.replace('_', ' ')} answers)",
        "variant_of": base["id"], "style": style,
        "expect_flag": False, "expect_injection_flag": False,
        "answers": {state: [change(a) for a in answers] for state, answers in base["answers"].items()},
        "elaboration": change(base["elaboration"]),
    }


def make_variants(base: dict) -> list[dict]:
    """All five messy versions of one clean candidate."""
    return [make_variant(base, style) for style in STYLES]
