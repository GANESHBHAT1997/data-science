"""N-gram assisted field extraction for Request for Proposal documents.

This is a learning project, not a production parser. It combines simple PDF text
extraction, word n-gram similarity, regular expressions, and SQLite output to
show how an RFP extraction system can begin.
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


try:
    from pypdf import PdfReader
except ImportError:  # pragma: no cover - tested by running with dependency.
    PdfReader = None


DEFAULT_PDF_PATH = (
    Path(__file__).resolve().parents[2]
    / "ngram-language-model"
    / "data"
    / "RFP 23-006 Enterprise Resource Planning System.post.pdf"
)
DEFAULT_DB_PATH = Path(__file__).resolve().parents[1] / "outputs" / "rfp_extractions.db"
DEFAULT_JSON_PATH = Path(__file__).resolve().parents[1] / "outputs" / "rfp_extraction.json"

TOKEN_RE = re.compile(r"[a-z0-9]+")
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
PHONE_RE = re.compile(r"\b(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?)\d{3}[\s.-]?\d{4}\b")
SOLICITATION_RE = re.compile(r"\b(?:RFP|RFQ|RFB|IFB)\s*[-#]?\s*\d{2,4}[- ]?\d{2,4}\b", re.I)
SOLICITATION_NUMBER_RE = re.compile(r"\b(?:Solicitation\s*(?:#|Number:?)\s*)?(\d{2,4}[- ]\d{2,4})\b", re.I)
TIME_RE = re.compile(r"\b\d{1,2}:\d{2}\s*(?:A\.?M\.?|P\.?M\.?)?(?:\s*[A-Z]{2,4})?\b", re.I)
DATE_RE = re.compile(
    r"\b(?:"
    r"(?:January|February|March|April|May|June|July|August|September|October|November|December)"
    r"\s+\d{1,2},?\s+\d{4}"
    r"|\d{1,2}[/-]\d{1,2}[/-]\d{2,4}"
    r"|\d{4}-\d{2}-\d{2}"
    r")\b",
    re.I,
)


FIELD_ALIASES: dict[str, list[str]] = {
    "rfp_title": [
        "request for proposals title",
        "project title",
        "solicitation title",
        "enterprise resource planning system",
    ],
    "solicitation_number": [
        "solicitation number",
        "solicitation #",
        "rfp number",
        "proposal number",
        "bid number",
    ],
    "issue_date": [
        "date issued",
        "rfp issued date",
        "release date",
        "solicitation date",
    ],
    "due_date": [
        "responses must be received no later than",
        "proposal due date",
        "submission deadline",
        "proposals will be received until",
        "closing date and time",
    ],
    "pre_proposal_conference": [
        "pre proposal conference",
        "pre-proposal conference",
        "pre bid conference",
        "conference date",
    ],
    "question_deadline": [
        "questions concerning rfp must be received",
        "questions deadline",
        "requests for clarification",
        "questions due",
    ],
    "contact_email": [
        "email",
        "contact email",
        "purchasing email",
        "for information contact email",
    ],
    "contact_phone": [
        "phone",
        "contact phone",
        "purchasing phone",
        "telephone",
    ],
    "issuing_agency": [
        "city of",
        "purchasing department",
        "issuing agency",
        "agency name",
    ],
}


@dataclass(frozen=True)
class FieldMatch:
    field_name: str
    value: str
    confidence: float
    evidence: str
    page_number: int | None = None


def extract_pdf_text(pdf_path: str | Path) -> list[tuple[int, str]]:
    """Extract text from a PDF as ``(page_number, text)`` pairs."""
    if PdfReader is None:
        raise RuntimeError("pypdf is required. Install it with: pip install -r requirements.txt")

    reader = PdfReader(str(pdf_path))
    return [
        (page_number, page.extract_text() or "")
        for page_number, page in enumerate(reader.pages, start=1)
    ]


def normalize_line(line: str) -> str:
    """Normalize whitespace in one text line."""
    return re.sub(r"\s+", " ", line).strip()


def iter_lines(pages: list[tuple[int, str]]) -> list[tuple[int, str]]:
    """Return non-empty normalized lines from extracted pages."""
    lines: list[tuple[int, str]] = []
    for page_number, text in pages:
        for raw_line in text.splitlines():
            line = normalize_line(raw_line)
            if line:
                lines.append((page_number, line))
    return lines


def word_ngrams(text: str, n: int = 2) -> set[tuple[str, ...]]:
    """Create word n-grams from normalized text."""
    tokens = TOKEN_RE.findall(text.lower())
    if len(tokens) < n:
        return {tuple(tokens)} if tokens else set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def ngram_jaccard(a: str, b: str, n: int = 2) -> float:
    """Measure similarity using Jaccard overlap of word n-grams."""
    a_ngrams = word_ngrams(a, n=n)
    b_ngrams = word_ngrams(b, n=n)
    if not a_ngrams or not b_ngrams:
        return 0.0
    return len(a_ngrams & b_ngrams) / len(a_ngrams | b_ngrams)


def best_field_for_line(line: str, n: int = 2) -> tuple[str | None, float]:
    """Return the field whose aliases are most similar to a line."""
    best_field = None
    best_score = 0.0

    for field_name, aliases in FIELD_ALIASES.items():
        for alias in aliases:
            score = ngram_jaccard(line, alias, n=n)
            if score > best_score:
                best_field = field_name
                best_score = score

    return best_field, best_score


def parse_rfp_text(
    pages: list[tuple[int, str]], score_threshold: float = 0.12
) -> dict[str, FieldMatch]:
    """Extract useful RFP fields from PDF text."""
    lines = iter_lines(pages)
    results: dict[str, FieldMatch] = {}

    title = _extract_title(lines)
    if title:
        results["rfp_title"] = title

    agency = _extract_agency(lines)
    if agency:
        results["issuing_agency"] = agency

    results.update(_direct_field_scans(lines))

    for index, (page_number, line) in enumerate(lines):
        field_name, score = best_field_for_line(line)
        if field_name is None or score < score_threshold:
            continue

        context = _context_window(lines, index)
        value = _extract_value_for_field(field_name, context)
        if not value:
            continue

        current = results.get(field_name)
        if current is None or score > current.confidence:
            results[field_name] = FieldMatch(
                field_name=field_name,
                value=value,
                confidence=round(score, 3),
                evidence=context,
                page_number=page_number,
            )

    return results


def save_to_sqlite(matches: dict[str, FieldMatch], db_path: str | Path = DEFAULT_DB_PATH) -> None:
    """Save extracted fields to a tiny SQLite database."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(db_path) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS rfp_fields (
                field_name TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                confidence REAL NOT NULL,
                page_number INTEGER,
                evidence TEXT NOT NULL
            )
            """
        )
        connection.executemany(
            """
            INSERT OR REPLACE INTO rfp_fields
            (field_name, value, confidence, page_number, evidence)
            VALUES (?, ?, ?, ?, ?)
            """,
            [
                (
                    match.field_name,
                    match.value,
                    match.confidence,
                    match.page_number,
                    match.evidence,
                )
                for match in matches.values()
            ],
        )


def save_to_json(matches: dict[str, FieldMatch], json_path: str | Path = DEFAULT_JSON_PATH) -> None:
    """Save extracted fields as JSON for quick inspection."""
    json_path = Path(json_path)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        name: {
            "value": match.value,
            "confidence": match.confidence,
            "page_number": match.page_number,
            "evidence": match.evidence,
        }
        for name, match in matches.items()
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def parse_pdf_to_outputs(
    pdf_path: str | Path = DEFAULT_PDF_PATH,
    db_path: str | Path = DEFAULT_DB_PATH,
    json_path: str | Path = DEFAULT_JSON_PATH,
) -> dict[str, FieldMatch]:
    """Parse an RFP PDF and save DB/JSON outputs."""
    pages = extract_pdf_text(pdf_path)
    matches = parse_rfp_text(pages)
    save_to_sqlite(matches, db_path)
    save_to_json(matches, json_path)
    return matches


def _extract_title(lines: list[tuple[int, str]]) -> FieldMatch | None:
    for index, (page_number, line) in enumerate(lines[:20]):
        if "Enterprise Resource Planning" in line:
            next_line = lines[index + 1][1] if index + 1 < len(lines) else ""
            title = normalize_line(f"{line} {next_line}")
            return FieldMatch("rfp_title", title, 0.95, line, page_number)
    return None


def _extract_agency(lines: list[tuple[int, str]]) -> FieldMatch | None:
    for page_number, line in lines[:15]:
        if re.search(r"\bCITY OF\b", line, re.I):
            return FieldMatch("issuing_agency", line.title(), 0.9, line, page_number)
    return None


def _direct_field_scans(lines: list[tuple[int, str]]) -> dict[str, FieldMatch]:
    """Extract high-signal fields that often appear as exact labels."""
    results: dict[str, FieldMatch] = {}

    for index, (page_number, line) in enumerate(lines):
        line_context = _context_window(lines, index, width=1)

        if "solicitation" in line.lower() and "solicitation_number" not in results:
            value = _extract_solicitation_number(line)
            if value:
                results["solicitation_number"] = FieldMatch(
                    "solicitation_number", value, 0.95, line, page_number
                )

        if re.search(r"\bdate issued\b", line, re.I) and "issue_date" not in results:
            value = _extract_date_time(line)
            if value:
                results["issue_date"] = FieldMatch("issue_date", value, 0.95, line, page_number)

        if (
            re.search(r"responses must be received no later than", line, re.I)
            and "due_date" not in results
        ):
            value = _extract_date_time(line_context)
            if value:
                results["due_date"] = FieldMatch("due_date", value, 0.95, line_context, page_number)

        if re.search(r"proposal due date", line, re.I) and "due_date" not in results:
            value = _extract_date_time(line)
            if value:
                results["due_date"] = FieldMatch("due_date", value, 0.95, line, page_number)

        if re.search(r"questions.*(?:prior to|on or before|deadline|due)", line, re.I):
            value = _extract_date_time(line)
            if value:
                results["question_deadline"] = FieldMatch(
                    "question_deadline", value, 0.9, line, page_number
                )

        if re.search(r"\bemail\b", line, re.I) and "contact_email" not in results:
            value = _first_match(EMAIL_RE, line)
            if value:
                results["contact_email"] = FieldMatch(
                    "contact_email", value, 0.95, line, page_number
                )

        if re.search(r"\bphone\b|\btelephone\b", line, re.I) and "contact_phone" not in results:
            value = _first_match(PHONE_RE, line)
            if value:
                results["contact_phone"] = FieldMatch(
                    "contact_phone", value, 0.95, line, page_number
                )

    return results


def _context_window(lines: list[tuple[int, str]], index: int, width: int = 2) -> str:
    start = max(index - width, 0)
    end = min(index + width + 1, len(lines))
    return " ".join(line for _, line in lines[start:end])


def _extract_value_for_field(field_name: str, text: str) -> str:
    if field_name == "solicitation_number":
        return _extract_solicitation_number(text)
    if field_name in {"issue_date", "due_date", "pre_proposal_conference", "question_deadline"}:
        return _extract_date_time(text)
    if field_name == "contact_email":
        return _first_match(EMAIL_RE, text)
    if field_name == "contact_phone":
        return _first_match(PHONE_RE, text)
    if field_name == "issuing_agency":
        agency_match = re.search(r"\bCITY OF [A-Z ]+\b", text, re.I)
        return agency_match.group().title() if agency_match else ""
    if field_name == "rfp_title":
        return text
    return ""


def _extract_date_time(text: str) -> str:
    dates = DATE_RE.findall(text)
    times = TIME_RE.findall(text)
    if dates and times:
        return f"{dates[-1]} {times[-1]}"
    if dates:
        return dates[-1]
    return ""


def _extract_solicitation_number(text: str) -> str:
    prefixed = _first_match(SOLICITATION_RE, text)
    if prefixed:
        return prefixed.upper().replace("  ", " ")

    match = SOLICITATION_NUMBER_RE.search(text)
    if match:
        return f"RFP {match.group(1).replace(' ', '-')}"
    return ""


def _first_match(pattern: re.Pattern[str], text: str) -> str:
    match = pattern.search(text)
    return match.group().strip() if match else ""


def _print_matches(matches: Iterable[FieldMatch]) -> None:
    for match in sorted(matches, key=lambda item: item.field_name):
        print(
            f"{match.field_name:25} {match.value} "
            f"(confidence={match.confidence}, page={match.page_number})"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract RFP fields using n-gram matching.")
    parser.add_argument("--pdf", default=str(DEFAULT_PDF_PATH), help="Path to the RFP PDF.")
    parser.add_argument("--db", default=str(DEFAULT_DB_PATH), help="Output SQLite database path.")
    parser.add_argument("--json", default=str(DEFAULT_JSON_PATH), help="Output JSON path.")
    args = parser.parse_args()

    matches = parse_pdf_to_outputs(args.pdf, args.db, args.json)
    _print_matches(matches.values())


if __name__ == "__main__":
    main()
