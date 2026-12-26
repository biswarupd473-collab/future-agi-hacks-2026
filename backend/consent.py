# consent.py
# Holds the AI-use notice shown to candidates before they agree, and its version string.
# It exists so the notice text lives in one place and every consent can be tied to the exact text the candidate saw.

# Change this string whenever NOTICE_POINTS changes, so stored consents show which text was agreed to.
CONSENT_VERSION = "2026-01-v2"

# How long data is kept. The app has no automatic deletion today, so the notice says exactly that.
# If an automatic retention rule is added later, change this sentence and bump CONSENT_VERSION.
RETENTION_TEXT = ("Your data is kept until you delete it or the employer deletes it. "
                  "The app does not delete it automatically.")

# Each point is (heading, text). The page shows them as a list under an "AI" badge.
NOTICE_POINTS = [
    ("AI is used", "An AI agent asks the questions, collects quotes from your answers and suggests scores. "
                   "A person makes every final decision. Nobody is rejected by the AI alone."),
    ("What is recorded", "Your answers, the pasted background text, and the optional name and contact you type. "
                         "Your name, age, gender, college name and photo are hidden from the scoring step."),
    ("How long it is kept", RETENTION_TEXT),
    ("Human review", "You can ask the employer for a person to review your result. "
                     "Use the contact details the employer gave you with this link."),
    ("Optional details", "After the interview you may add your age band and gender. You can skip both, and there is a \"prefer not to say\" choice. "
                         "They are never used for scoring or for any decision. They are only counted in group totals, so the employer can check "
                         "that the process treats groups fairly. If the job has a physical requirement, you may also share height and weight, "
                         "which are never scored either."),
    ("Delete your data", "Press \"Delete my data\" on the interview page at any time. "
                         "Your answers, evidence, scores and flags are removed."),
]


GITHUB_POINT = ("GitHub link (optional)", "If you add a GitHub link, public information from it (languages, recent commits, tests, README) "
                      "is read and shown to the employer only. It is never given to the scoring step and never lowers a score.")


VOICE_POINT = ("Voice (optional)", "You can dictate answers with your browser's speech recognition and have questions read aloud. "
                    "Your browser's vendor (for example Google or Microsoft) may process your audio. This app never receives or "
                    "stores audio, only the text you send, and you can always type instead.")

DOCUMENT_POINT = ("Document check (optional)", "After the interview you may upload a picture of a degree or certificate. An AI model reads the credential, "
                  "the issuer and the year. The picture is not stored, only those details are, and only the employer sees them. They never change a score.")
BACKGROUND_POINT = ("Background check", "An employer may ask for a background check only after a person has shortlisted you. It runs only if you "
                    "agree at that time, and you can say no. We do not keep your legal name; only a result code is stored. A result never changes "
                    "a score or decides anything alone.")


def version(github: bool = False, voice: bool = False, documents: bool = False, background: bool = False) -> str:
    """The notice version a candidate agrees to. It changes when an extra paragraph is shown."""
    return (CONSENT_VERSION + ("+github" if github else "") + ("+voice" if voice else "")
            + ("+docs" if documents else "") + ("+bgcheck" if background else ""))


def get_notice(github: bool = False, voice: bool = False, documents: bool = False, background: bool = False) -> dict:
    """Return the notice for the consent page.
    Input: one flag per optional feature that is switched on for this role or server; each adds one paragraph.
    Output: {"version": str, "points": [{"heading": str, "text": str}, ...]}.
    """
    points = (NOTICE_POINTS + ([GITHUB_POINT] if github else []) + ([VOICE_POINT] if voice else [])
              + ([DOCUMENT_POINT] if documents else []) + ([BACKGROUND_POINT] if background else []))
    return {"version": version(github, voice, documents, background),
            "points": [{"heading": heading, "text": text} for heading, text in points]}
