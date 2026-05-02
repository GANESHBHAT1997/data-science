from src.regex_text_parser import (
    anonymize_personal_info,
    extract_entities,
    regex_tokenize,
    word_frequencies,
    words_only,
)


SAMPLE = """
Contact Dr. Rao at rao.lab@example.edu or +91 98765 43210.
Read https://example.com/nlp-notes on 2026-05-02. #NLP @student
"""


def test_extract_entities():
    entities = extract_entities(SAMPLE)

    assert entities["emails"] == ["rao.lab@example.edu"]
    assert entities["urls"] == ["https://example.com/nlp-notes"]
    assert entities["dates"] == ["2026-05-02"]
    assert entities["hashtags"] == ["#NLP"]
    assert entities["mentions"] == ["@student"]


def test_anonymize_personal_info():
    masked = anonymize_personal_info(SAMPLE)

    assert "rao.lab@example.edu" not in masked
    assert "<EMAIL>" in masked
    assert "<PHONE>" in masked


def test_regex_tokenize_has_named_types():
    tokens = regex_tokenize("I love #NLP and regex!")
    kinds = [token.kind for token in tokens]

    assert "HASHTAG" in kinds
    assert "WORD" in kinds
    assert tokens[-1].kind == "PUNCT"


def test_words_only():
    words = words_only("Tokenization prepares text for RegEx practice.")

    assert words == ["tokenization", "prepares", "text", "for", "regex", "practice"]


def test_word_frequencies():
    counts = word_frequencies("Regex helps clean text. Regex helps tokenize text.")

    assert counts["regex"] == 2
    assert counts["helps"] == 2
    assert counts["text"] == 2
