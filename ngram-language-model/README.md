# N-Gram Language Model

This mini project explores n-gram language models from chapter 3 of *Speech and
Language Processing*.

It covers:

- tokenizing text into simple word and punctuation tokens
- splitting text into sentences
- creating unigrams, bigrams, and trigrams
- training an add-k smoothed n-gram language model
- calculating conditional probabilities like `P(language | natural)`
- calculating sentence perplexity
- generating small text samples from learned n-gram probabilities

## Project Structure

```text
ngram-language-model/
├── notebooks/
│   └── ngram_language_model.ipynb
├── src/
│   └── ngram_model.py
├── tests/
│   └── test_ngram_model.py
├── requirements.txt
└── README.md
```

## How to Run

Open this notebook in VS Code:

```text
notebooks/ngram_language_model.ipynb
```

To run tests from this project folder:

```bash
pip install -r requirements.txt
pytest
```

## Main Ideas

An n-gram model estimates the next word using the previous `n - 1` words.

For a bigram model:

```text
P(w_i | w_{i-1})
```

For a trigram model:

```text
P(w_i | w_{i-2}, w_{i-1})
```

This project keeps the implementation small so the math and code stay visible.
