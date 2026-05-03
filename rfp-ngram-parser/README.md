# RFP N-Gram Parser

This mini project starts a document parsing system for Request for Proposal
documents. The goal is to extract required fields from RFP PDFs even when
different documents use slightly different wording.

The current version uses:

- PDF text extraction with `pypdf`
- word n-gram similarity to match field labels
- regular expressions to extract values after likely labels are found
- SQLite storage for extracted fields
- JSON output for quick inspection

## Target Fields

The parser currently looks for:

- `rfp_title`
- `solicitation_number`
- `issue_date`
- `due_date`
- `pre_proposal_conference`
- `question_deadline`
- `contact_email`
- `contact_phone`
- `issuing_agency`

## Why N-Grams Help

Different RFPs may express the same field in different ways:

```text
Proposal Due Date
Responses must be received no later than
Submission deadline
Closing date and time
```

Instead of checking only exact strings, this project compares each PDF line to a
small list of field aliases using word n-gram overlap.

## How to Run

From this project folder:

```bash
pip install -r requirements.txt
python -m src.rfp_ngram_parser
```

By default, it parses:

```text
../ngram-language-model/data/RFP 23-006 Enterprise Resource Planning System.post.pdf
```

Outputs are written to:

```text
outputs/rfp_extractions.db
outputs/rfp_extraction.json
```

To inspect the SQLite database:

```bash
sqlite3 outputs/rfp_extractions.db "select * from rfp_fields;"
```

## Limits

This is intentionally a learning project. Production RFP parsing would need more
robust layout handling, table extraction, OCR for scanned PDFs, validation
rules, and a richer field schema.
