from src.ngram_model import (
    NGramLanguageModel,
    make_ngrams,
    replace_rare_words,
    split_sentences,
    tokenize,
)


TEXT = """
I like natural language processing.
I like language models.
Language models predict words.
"""


def test_tokenize():
    assert tokenize("I like NLP!") == ["i", "like", "nlp", "!"]


def test_split_sentences():
    sentences = split_sentences("I like NLP. N-grams are useful!")

    assert sentences == [["i", "like", "nlp", "."], ["n", "grams", "are", "useful", "!"]]


def test_replace_rare_words():
    sentences = split_sentences(TEXT)
    replaced = replace_rare_words(sentences, min_count=2)

    assert "<unk>" in replaced[0]
    assert "like" in replaced[0]
    assert "language" in replaced[0]


def test_make_ngrams():
    assert make_ngrams(["i", "like", "nlp"], 2) == [
        ("i", "like"),
        ("like", "nlp"),
    ]


def test_bigram_probability_with_smoothing():
    sentences = replace_rare_words(split_sentences(TEXT), min_count=1)
    model = NGramLanguageModel(n=2, k=1.0).fit(sentences)

    probability = model.probability("like", ("i",))

    assert 0 < probability < 1


def test_perplexity_is_positive():
    sentences = replace_rare_words(split_sentences(TEXT), min_count=1)
    model = NGramLanguageModel(n=2, k=1.0).fit(sentences)

    assert model.perplexity(sentences) > 0


def test_generate_returns_tokens():
    sentences = replace_rare_words(split_sentences(TEXT), min_count=1)
    model = NGramLanguageModel(n=2, k=1.0).fit(sentences)

    generated = model.generate(seed=7, max_tokens=5)

    assert isinstance(generated, list)
    assert len(generated) <= 5
