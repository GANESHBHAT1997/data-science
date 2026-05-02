"""Small RegEx utilities for NLP-style text preprocessing.

This module is intentionally beginner-friendly: each function focuses on one
common text processing job that appears before tokenization.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass


EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
PHONE_RE = re.compile(
    r"""
    (?:
        (?:\+?\d{1,3}[\s.-]?)?
        (?:\(?\d{3}\)?[\s.-]?)?
        \d{3}[\s.-]?\d{4}
    )
    """,
    re.VERBOSE,
)
URL_RE = re.compile(r"https?://[^\s]+|www\.[^\s]+")
DATE_RE = re.compile(
    r"\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}-\d{2}-\d{2})\b"
)
HASHTAG_RE = re.compile(r"#[A-Za-z0-9_]+")
MENTION_RE = re.compile(r"(?<![\w.+-])@[A-Za-z0-9_]+")
WHITESPACE_RE = re.compile(r"\s+")

TOKEN_RE = re.compile(
    r"""
    (?P<URL>https?://[^\s]+|www\.[^\s]+)
    |(?P<EMAIL>\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b)
    |(?P<HASHTAG>\#[A-Za-z0-9_]+)
    |(?P<MENTION>(?<![\w.+-])@[A-Za-z0-9_]+)
    |(?P<NUMBER>\b\d+(?:\.\d+)?%?\b)
    |(?P<WORD>\b[A-Za-z]+(?:'[A-Za-z]+)?\b)
    |(?P<PUNCT>[.!?,;:()\[\]{}"'-])
    """,
    re.VERBOSE,
)


@dataclass(frozen=True)
class Token:
    text: str
    kind: str
    start: int
    end: int


def normalize_whitespace(text: str) -> str:
    """Replace repeated whitespace with a single space."""
    return WHITESPACE_RE.sub(" ", text).strip()


def anonymize_personal_info(text: str) -> str:
    """Mask emails and phone numbers in text."""
    text = EMAIL_RE.sub("<EMAIL>", text)
    text = PHONE_RE.sub("<PHONE>", text)
    return text


def extract_entities(text: str) -> dict[str, list[str]]:
    """Extract a few useful entities with regular expressions."""
    return {
        "emails": EMAIL_RE.findall(text),
        "phones": [match.group().strip() for match in PHONE_RE.finditer(text)],
        "urls": URL_RE.findall(text),
        "dates": DATE_RE.findall(text),
        "hashtags": HASHTAG_RE.findall(text),
        "mentions": MENTION_RE.findall(text),
    }


def regex_tokenize(text: str) -> list[Token]:
    """Tokenize text using named RegEx groups."""
    return [
        Token(
            text=match.group(),
            kind=match.lastgroup or "UNKNOWN",
            start=match.start(),
            end=match.end(),
        )
        for match in TOKEN_RE.finditer(text)
    ]


def clean_for_nlp(text: str) -> str:
    """Prepare raw text for simple NLP experiments."""
    text = URL_RE.sub(" ", text)
    text = anonymize_personal_info(text)
    text = text.lower()
    return normalize_whitespace(text)


def word_frequencies(text: str) -> Counter[str]:
    """Count word-like tokens after basic cleaning."""
    tokens = regex_tokenize(clean_for_nlp(text))
    words = [token.text for token in tokens if token.kind == "WORD"]
    return Counter(words)


def words_only(text: str) -> list[str]:
    """Return lowercase word tokens only."""
    return [
        token.text
        for token in regex_tokenize(clean_for_nlp(text))
        if token.kind == "WORD"
    ]
