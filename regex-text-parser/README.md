# RegEx Text Parser for NLP Practice

This mini project converts RegEx theory into small NLP-style Python exercises.
It covers:

- matching emails, phone numbers, URLs, dates, hashtags, and mentions
- cleaning raw text before tokenization
- creating a simple RegEx tokenizer with named token types
- counting word frequencies

## Project Structure

```text
regex-text-parser/
├── notebooks/
│   └── regex_nlp_text_parser.ipynb
├── src/
│   └── regex_text_parser.py
├── tests/
│   └── test_regex_text_parser.py
├── requirements.txt
└── README.md
```

## How to Run

Open the notebook in VS Code:

```text
notebooks/regex_nlp_text_parser.ipynb
```

To run tests from the project folder:

```bash
pip install -r requirements.txt
pytest
```

## Why This Helps With NLP

Before learning language models, you need to understand how raw text is cleaned,
matched, and converted into useful tokens. RegEx is a practical bridge between
raw strings and tokenized text.
