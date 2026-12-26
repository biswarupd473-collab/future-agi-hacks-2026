# intake.py
# Logic for the employer intake: check uploaded files, read text from them (pictures via
# the vision model), check weights, and list clarifying questions for missing information.
# It exists so the route stays thin and this logic can be tested without a web server.

import base64
import io
import json
import uuid
from pathlib import Path

from pydantic import BaseModel
from pypdf import PdfReader

from backend.llm import LLMError, call_llm_json, load_prompt
from backend.qualities import QUALITIES
from backend.redaction import redact
from backend.tracing import traced_step

ROOT = Path(__file__).resolve().parent.parent
UPLOAD_DIR = ROOT / "uploads"  # ignored by git

MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_FILES = 10

# File type is decided from the first bytes of the file, not from its name,
# because a name or content-type header can be faked.
IMAGE_SIGNATURES = {
    b"\x89PNG\r\n\x1a\n": ("png", "image/png"),
    b"\xff\xd8\xff": ("jpg", "image/jpeg"),
    b"GIF87a": ("gif", "image/gif"),
    b"GIF89a": ("gif", "image/gif"),
}


class IntakeError(Exception):
    """A problem with the employer's input. The message is safe to show to the user."""


class ImageReading(BaseModel):
    """What the vision model returns for one picture."""
    text: str
    requirements: list[str] = []


def detect_file_type(filename: str, data: bytes) -> tuple[str, str, str]:
    """Work out what kind of file this is.

    Input: the original file name and the file bytes.
    Output: (kind, extension, mime) where kind is "image", "pdf" or "text".
    Errors: IntakeError if the file is empty, too big, or not an image/PDF/text file.
    """
    if not data:
        raise IntakeError(f"'{filename}' is empty.")
    if len(data) > MAX_FILE_BYTES:
        raise IntakeError(f"'{filename}' is too big. The limit is 10 MB per file.")
    if data.startswith(b"%PDF"):
        return "pdf", "pdf", "application/pdf"
    for signature, (ext, mime) in IMAGE_SIGNATURES.items():
        if data.startswith(signature):
            return "image", ext, mime
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image", "webp", "image/webp"
    if filename.lower().endswith(".txt"):
        try:
            data.decode("utf-8")
            return "text", "txt", "text/plain"
        except UnicodeDecodeError:
            pass
    raise IntakeError(
        f"'{filename}' is not supported. Upload a PNG, JPG, GIF, WEBP picture, a PDF, or a .txt file.")


def read_image(data: bytes, mime: str) -> str:
    """Read the text and requirements from a picture with the vision model.

    Input: image bytes and mime type.
    Output: the text found, followed by a list of requirements if any.
    Errors: IntakeError if the model cannot be reached or answers badly.
    """
    data_url = f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"
    messages = [{"role": "user", "content": [
        {"type": "text", "text": "Read this employer picture."},
        {"type": "image_url", "image_url": {"url": data_url}},
    ]}]
    try:
        with traced_step("read_picture"):
            reading = call_llm_json(load_prompt("read_image"), messages, ImageReading, timeout=90)
    except LLMError as error:
        raise IntakeError(f"Could not read a picture: {error}")
    text = reading.text.strip()
    if reading.requirements:
        text += "\n\nRequirements seen:\n" + "\n".join(f"- {r}" for r in reading.requirements)
    return text.strip()


def read_pdf(data: bytes) -> str:
    """Extract text from a PDF. Returns "" for scanned PDFs that have no text layer."""
    try:
        reader = PdfReader(io.BytesIO(data))
        return "\n".join((page.extract_text() or "") for page in reader.pages).strip()
    except Exception:
        # pypdf raises many different error types for broken or encrypted files.
        raise IntakeError("Could not read this PDF. It may be damaged or password protected.")


def extract_text(kind: str, mime: str, data: bytes) -> str:
    """Return the text inside a file of the given kind (see detect_file_type)."""
    if kind == "image":
        return read_image(data, mime)
    if kind == "pdf":
        return read_pdf(data)
    return data.decode("utf-8").strip()


def save_upload(role_id: int, ext: str, data: bytes) -> str:
    """Save a file under uploads/<role_id>/ with a random name and return its path.

    The user's file name is never used, so it cannot point outside the uploads folder.
    """
    folder = UPLOAD_DIR / str(role_id)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{uuid.uuid4().hex}.{ext}"
    path.write_bytes(data)
    return str(path)


def parse_weights(raw: str) -> dict[str, int]:
    """Parse the weights JSON, e.g. {"skill": 30}, keeping only known qualities.

    Input: JSON text (may be empty).
    Output: dict of quality key -> whole number from 0 to 100.
    Errors: IntakeError for bad JSON, unknown quality names, or values outside 0-100.
    """
    if not raw.strip():
        return {}
    try:
        weights = json.loads(raw)
    except ValueError:
        raise IntakeError("Weights must be valid JSON.")
    if not isinstance(weights, dict):
        raise IntakeError("Weights must be an object like {\"skill\": 30}.")
    for key, value in weights.items():
        if key not in QUALITIES:
            raise IntakeError(f"Unknown quality in weights: {key}")
        # bool is a subclass of int in Python, so exclude it explicitly.
        if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 100:
            raise IntakeError(f"Weight for {key} must be a whole number from 0 to 100.")
    return weights


MAX_CUSTOM_FIELDS = 10
MAX_CUSTOM_NAME_CHARS = 60


def parse_custom_fields(raw: str, reserved: set[str], max_value_chars: int) -> dict[str, str]:
    """Parse extra job details the employer added, e.g. [{"name": "Dress code", "value": "Smart casual"}].

    Input: JSON text (may be empty), the names already used by the standard fields, and the longest allowed value.
    Output: dict of name -> value. Rows with an empty name and an empty value are skipped, and so are rows with
        a name but no value (nothing to tell the model).
    Errors: IntakeError for bad JSON, too many rows, a value without a name, a name that is too long or clashes
        with a standard field or another row, or a value that is too long.
    """
    if not raw.strip():
        return {}
    try:
        rows = json.loads(raw)
    except ValueError:
        raise IntakeError("Custom attributes must be valid JSON.")
    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
        raise IntakeError("Custom attributes must be a list of {name, value} items.")
    if len(rows) > MAX_CUSTOM_FIELDS:
        raise IntakeError(f"Too many custom attributes. The limit is {MAX_CUSTOM_FIELDS}.")
    result: dict[str, str] = {}
    for row in rows:
        name, value = row.get("name", ""), row.get("value", "")
        if not isinstance(name, str) or not isinstance(value, str):
            raise IntakeError("Each custom attribute needs a text name and a text value.")
        # Collapse all whitespace (including newlines) so a name cannot break the line it is shown on.
        name, value = " ".join(name.split()), value.strip()
        if not name and not value:
            continue
        if not name:
            raise IntakeError("A custom attribute has a value but no name.")
        if len(name) > MAX_CUSTOM_NAME_CHARS:
            raise IntakeError(f"A custom attribute name is too long (limit {MAX_CUSTOM_NAME_CHARS} characters).")
        if len(value) > max_value_chars:
            raise IntakeError(f"Custom attribute '{name}' is too long (limit {max_value_chars} characters).")
        if name.lower() in reserved or name.lower() in {k.lower() for k in result}:
            raise IntakeError(f"The custom attribute name '{name}' is already used.")
        if value:
            result[name] = value
    return result


def clarifying_questions(fields: dict, weights: dict, has_files: bool) -> list[str]:
    """List what is missing, as questions, instead of guessing.

    Input: the typed fields, the parsed weights, and whether any file was uploaded.
    Output: a list of questions (empty if nothing important is missing).
    The work description and must-haves may come from uploaded files, so they only
    count as missing when there are no files either.
    """
    questions = []

    def blank(name: str) -> bool:
        return not fields.get(name, "").strip()

    if not fields.get("title", "").strip():
        questions.append("What is the job title?")
    if blank("work_description") and not has_files:
        questions.append("What will this person do day to day? Type it or upload a picture of your notes.")
    if blank("must_haves") and not has_files:
        questions.append("What skills or things must the person have (must-haves)?")
    if blank("hours"):
        questions.append("How many hours per week, and which hours?")
    if blank("location"):
        questions.append("Is the work on-site, remote or mixed, and where?")
    if blank("pay_range"):
        questions.append("What is the pay range?")
    if blank("success_measures"):
        questions.append("What does success look like in this role (for example tasks per week or response time)?")
    # "clear_need" is not asked: the employer's approval of the brief covers it (it counts as 0).
    for key, label in QUALITIES.items():
        if key != "clear_need" and key not in weights:
            questions.append(f"How important is '{label}' from 0 (not at all) to 100 (most important)?")
    return questions

# Key under which the employer's real task is saved inside roles.conditions_json.
REAL_TASK_KEY = "real_task"


def clean_real_task(raw: str, max_chars: int) -> str:
    """Check and clean the optional real task the employer pastes (a real problem from their work).
    Input: the text and the length limit. Output: the text with emails, phone numbers and similar details
    removed (the questions are shown to every candidate, and a pasted complaint can hold customer details),
    or "" if blank. Errors: IntakeError if it is too long.
    """
    text = (raw or "").strip()
    if len(text) > max_chars:
        raise IntakeError(f"'real_task' is too long (limit {max_chars} characters).")
    return redact(text, first_line_name=False).text if text else ""
