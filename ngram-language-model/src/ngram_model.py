"""A small n-gram language model for NLP practice.

The goal is clarity over cleverness. This module implements the core ideas from
an introductory n-gram chapter: counts, conditional probability, smoothing,
perplexity, and simple text generation.
"""

from __future__ import annotations

import math
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field


TOKEN_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|\d+(?:\.\d+)?|[.!?]")
SENTENCE_ENDINGS = {".", "!", "?"}


def tokenize(text: str) -> list[str]:
    """Tokenize text into lowercase words, numbers, and sentence punctuation."""
    return [match.group().lower() for match in TOKEN_RE.finditer(text)]


def split_sentences(text: str) -> list[list[str]]:
    """Split text into tokenized sentences."""
    sentences: list[list[str]] = []
    current: list[str] = []

    for token in tokenize(text):
        current.append(token)
        if token in SENTENCE_ENDINGS:
            sentences.append(current)
            current = []

    if current:
        sentences.append(current)

    return sentences


def replace_rare_words(
    sentences: list[list[str]], min_count: int = 2, unknown_token: str = "<unk>"
) -> list[list[str]]:
    """Replace rare words with an unknown token."""
    counts = Counter(token for sentence in sentences for token in sentence)
    return [
        [token if counts[token] >= min_count else unknown_token for token in sentence]
        for sentence in sentences
    ]


def make_ngrams(tokens: list[str], n: int) -> list[tuple[str, ...]]:
    """Create n-grams from a list of tokens."""
    if n <= 0:
        raise ValueError("n must be greater than 0")
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


@dataclass
class NGramLanguageModel:
    """A simple add-k smoothed n-gram language model."""

    n: int = 2
    k: float = 1.0
    unknown_token: str = "<unk>"
    start_token: str = "<s>"
    end_token: str = "</s>"
    vocabulary: set[str] = field(default_factory=set)
    ngram_counts: Counter[tuple[str, ...]] = field(default_factory=Counter)
    context_counts: Counter[tuple[str, ...]] = field(default_factory=Counter)
    next_token_counts: dict[tuple[str, ...], Counter[str]] = field(
        default_factory=lambda: defaultdict(Counter)
    )

    def fit(self, sentences: list[list[str]]) -> "NGramLanguageModel":
        """Train the model from tokenized sentences."""
        if self.n <= 0:
            raise ValueError("n must be greater than 0")
        if self.k < 0:
            raise ValueError("k must be non-negative")

        self.vocabulary = {
            token
            for sentence in sentences
            for token in sentence
            if token not in SENTENCE_ENDINGS and token != self.start_token
        }
        self.vocabulary.update({self.unknown_token, self.end_token})

        for sentence in sentences:
            padded = self._pad_sentence(sentence)
            for ngram in make_ngrams(padded, self.n):
                context = ngram[:-1]
                token = ngram[-1]
                self.ngram_counts[ngram] += 1
                self.context_counts[context] += 1
                self.next_token_counts[context][token] += 1

        return self

    def probability(self, token: str, context: tuple[str, ...]) -> float:
        """Return P(token | context) with add-k smoothing."""
        context = self._normalize_context(context)
        token = self._normalize_token(token)

        vocab_size = len(self.vocabulary)
        numerator = self.ngram_counts[context + (token,)] + self.k
        denominator = self.context_counts[context] + self.k * vocab_size

        if denominator == 0:
            return 0.0

        return numerator / denominator

    def sentence_log_probability(self, sentence: list[str]) -> float:
        """Return the natural-log probability of a tokenized sentence."""
        padded = self._pad_sentence([self._normalize_token(token) for token in sentence])
        log_probability = 0.0

        for ngram in make_ngrams(padded, self.n):
            probability = self.probability(ngram[-1], ngram[:-1])
            if probability == 0:
                return float("-inf")
            log_probability += math.log(probability)

        return log_probability

    def perplexity(self, sentences: list[list[str]]) -> float:
        """Compute perplexity for tokenized sentences."""
        total_log_probability = 0.0
        token_count = 0

        for sentence in sentences:
            total_log_probability += self.sentence_log_probability(sentence)
            token_count += len(sentence) + 1

        if token_count == 0:
            raise ValueError("cannot compute perplexity for empty input")
        if total_log_probability == float("-inf"):
            return float("inf")

        return math.exp(-total_log_probability / token_count)

    def generate(
        self,
        max_tokens: int = 20,
        seed: int | None = None,
        prompt: list[str] | None = None,
    ) -> list[str]:
        """Generate text by sampling one token at a time."""
        rng = random.Random(seed)
        context = self._initial_context(prompt)
        generated: list[str] = list(prompt or [])

        for _ in range(max_tokens):
            token = self._sample_next_token(context, rng)
            if token == self.end_token:
                break
            generated.append(token)
            context = (context + (token,))[-(self.n - 1) :] if self.n > 1 else ()

        return generated

    def _pad_sentence(self, sentence: list[str]) -> list[str]:
        start_tokens = [self.start_token] * max(self.n - 1, 0)
        cleaned_sentence = [token for token in sentence if token not in SENTENCE_ENDINGS]
        return start_tokens + cleaned_sentence + [self.end_token]

    def _normalize_context(self, context: tuple[str, ...]) -> tuple[str, ...]:
        if self.n == 1:
            return ()

        expected_length = self.n - 1
        context = tuple(self._normalize_token(token) for token in context)
        if len(context) < expected_length:
            padding = (self.start_token,) * (expected_length - len(context))
            return padding + context
        return context[-expected_length:]

    def _normalize_token(self, token: str) -> str:
        if token in {self.start_token, self.end_token}:
            return token
        return token if token in self.vocabulary else self.unknown_token

    def _initial_context(self, prompt: list[str] | None) -> tuple[str, ...]:
        if self.n == 1:
            return ()
        if not prompt:
            return (self.start_token,) * (self.n - 1)
        return self._normalize_context(tuple(prompt))

    def _sample_next_token(self, context: tuple[str, ...], rng: random.Random) -> str:
        context = self._normalize_context(context)
        candidates = sorted(
            token
            for token in self.vocabulary
            if token not in {self.unknown_token, *SENTENCE_ENDINGS}
        )
        weights = [self.probability(token, context) for token in candidates]
        return rng.choices(candidates, weights=weights, k=1)[0]
