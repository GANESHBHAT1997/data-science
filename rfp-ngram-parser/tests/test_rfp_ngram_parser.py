from src.rfp_ngram_parser import (
    best_field_for_line,
    ngram_jaccard,
    parse_rfp_text,
    word_ngrams,
)


SAMPLE_PAGES = [
    (
        1,
        """
        CITY OF NEW BRAUNFELS
        REQUEST FOR PROPOSALS
        Enterprise Resource Planning (ERP) System and Implementation Services
        Solicitation # RFP 23-006
        Date Issued: December 15, 2022
        RESPONSES MUST BE RECEIVED NO LATER THAN:
        3:00 P.M. CST FEBRUARY 2, 2023
        New Braunfels Purchasing Department: Phone: 830-221-4089
        Email: bcoleman@newbraunfels.gov
        """,
    )
]


def test_word_ngrams():
    assert word_ngrams("proposal due date", n=2) == {
        ("proposal", "due"),
        ("due", "date"),
    }


def test_ngram_jaccard():
    similar = ngram_jaccard("Proposal Due Date", "proposal due date")
    different = ngram_jaccard("Contact Email", "proposal due date")

    assert similar > different


def test_best_field_for_line():
    field_name, score = best_field_for_line("Proposal Due Date: February 2, 2023")

    assert field_name == "due_date"
    assert score > 0


def test_parse_rfp_text():
    results = parse_rfp_text(SAMPLE_PAGES)

    assert results["issuing_agency"].value == "City Of New Braunfels"
    assert "Enterprise Resource Planning" in results["rfp_title"].value
    assert results["solicitation_number"].value == "RFP 23-006"
    assert results["issue_date"].value == "December 15, 2022"
    assert results["due_date"].value == "FEBRUARY 2, 2023 3:00 P.M. CST"
    assert results["contact_phone"].value == "830-221-4089"
    assert results["contact_email"].value == "bcoleman@newbraunfels.gov"
