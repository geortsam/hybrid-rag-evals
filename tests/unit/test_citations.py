import pytest

from hybrid_rag.domain.models import (
    ABSTENTION_MESSAGE,
    AbstentionReason,
    CitationStatus,
    CitationVerification,
    GroundedAnswer,
)
from hybrid_rag.generation.citations import (
    Policy,
    is_abstention,
    split_sentences,
    uncited_sentences,
    verify_answer,
)

CTX = frozenset({"billing:c0000", "billing:c0001", "errors:c0000"})


def v(raw: str, policy: Policy = "drop") -> tuple[GroundedAnswer, CitationVerification]:
    return verify_answer(raw, CTX, policy=policy)


def keys(answer: GroundedAnswer) -> list[str]:
    return [c.key for c in answer.citations]


def test_clean_answer_passes_through_unchanged() -> None:
    raw = "Refunds take 5 business days [billing:c0000]. Invoices are monthly [billing:c0001]."
    answer, ver = v(raw)
    assert not answer.abstained
    assert answer.text == raw
    assert keys(answer) == ["billing:c0000", "billing:c0001"]
    assert [len(s.citations) for s in answer.sentences] == [1, 1]
    assert ver.clean and ver.kept_sentences == 2
    assert answer.citation_checks == {k: CitationStatus.VALID for k in keys(answer)}


def test_citation_after_full_stop_belongs_to_preceding_sentence() -> None:
    answer, ver = v("Refunds take 5 days. [billing:c0000] Invoices are monthly. [billing:c0001]")
    assert [s.citations[0].key for s in answer.sentences] == ["billing:c0000", "billing:c0001"]
    assert ver.dropped_sentences == 0


def test_citation_only_line_attaches_to_previous_sentence() -> None:
    answer, ver = v("Refunds take 5 days.\n[billing:c0000]")
    assert not answer.abstained
    assert answer.sentences[0].text == "Refunds take 5 days. [billing:c0000]"
    assert ver.dropped_sentences == 0


def test_hallucinated_citation_is_removed_and_its_sentence_dropped() -> None:
    answer, ver = v("Refunds take 5 days [billing:c0000]. Shipping is free [shipping:c0003].")
    assert answer.text == "Refunds take 5 days [billing:c0000]."
    assert ver.statuses["shipping:c0003"] is CitationStatus.NOT_IN_CONTEXT
    assert ver.removed_citations == ("shipping:c0003",)
    assert ver.dropped_sentences == 1
    assert not ver.clean


def test_invalid_citation_next_to_a_valid_one_is_stripped() -> None:
    answer, _ = v("Refunds take 5 days [billing:c0000][billing:c0999].")
    assert answer.text == "Refunds take 5 days [billing:c0000]."


def test_grouped_citations_are_normalised() -> None:
    answer, _ = v("Keys expire and must be rotated [errors:c0000, billing:c0000].")
    assert answer.text == "Keys expire and must be rotated [errors:c0000][billing:c0000]."
    assert len(answer.sentences[0].citations) == 2


@pytest.mark.parametrize("token", ["[1]", "[doc 2]", "[billing]", "[source: billing:c0000]"])
def test_malformed_citations_do_not_count(token: str) -> None:
    answer, ver = v(f"Refunds take 5 days {token}.")
    assert answer.abstained
    assert answer.abstention_reason is AbstentionReason.CITATION_VERIFICATION_FAILED
    assert ver.statuses[token] is CitationStatus.MALFORMED


def test_ordinary_brackets_are_left_alone() -> None:
    answer, ver = v("The form says [sic] refunds take 5 days [billing:c0000].")
    assert "[sic]" in answer.text
    assert ver.statuses == {"billing:c0000": CitationStatus.VALID}


def test_drop_policy_removes_uncited_sentences_reject_policy_abstains() -> None:
    raw = "Here is what I found. Refunds take 5 days [billing:c0000]. Also call support."
    dropped, ver = v(raw)
    assert dropped.text == "Refunds take 5 days [billing:c0000]."
    assert ver.dropped_sentences == 2
    rejected, ver2 = v(raw, "reject")
    assert rejected.abstained
    assert rejected.abstention_reason is AbstentionReason.CITATION_VERIFICATION_FAILED
    assert ver2.kept_sentences == 1


def test_reject_policy_accepts_clean_answers() -> None:
    answer, _ = v("Refunds take 5 days [billing:c0000].", "reject")
    assert not answer.abstained


@pytest.mark.parametrize(
    "raw",
    [
        ABSTENTION_MESSAGE,
        ABSTENTION_MESSAGE + ".",
        "insufficient evidence in the provided documents!",
        f'"{ABSTENTION_MESSAGE}"',
        # A citation does not turn a refusal into an answer:
        f"{ABSTENTION_MESSAGE} [billing:c0000].",
    ],
)
def test_model_abstention_is_recognised(raw: str) -> None:
    answer, ver = v(raw)
    assert answer.abstained
    assert answer.abstention_reason is AbstentionReason.MODEL_ABSTAINED
    assert answer.text == ABSTENTION_MESSAGE
    assert ver.model_abstained


def test_partial_answer_keeps_the_supported_part() -> None:
    raw = f"Refunds take 5 days [billing:c0000]. {ABSTENTION_MESSAGE} about shipping."
    policies: tuple[Policy, ...] = ("drop", "reject")
    for policy in policies:
        answer, ver = v(raw, policy)
        assert answer.text == "Refunds take 5 days [billing:c0000]."
        assert ver.dropped_sentences == 0


def test_answers_with_only_unverifiable_citations_abstain() -> None:
    for raw in ["Refunds take 5 days [other:c0001].", "Refunds take 5 days.", "", "  \n "]:
        answer, _ = v(raw)
        assert answer.abstention_reason is AbstentionReason.CITATION_VERIFICATION_FAILED


def test_abbreviations_list_markers_and_lines_are_preserved() -> None:
    raw = (
        "Strong ciphers are used, e.g. AES-256 [errors:c0000].\n"
        "1. Rotate keys [errors:c0000]\n"
        "- Retry with backoff [errors:c0000]"
    )
    answer, ver = v(raw)
    assert ver.dropped_sentences == 0
    assert answer.text.split("\n") == raw.split("\n")
    assert len(answer.citations) == 1


def test_split_sentences() -> None:
    assert split_sentences('He said "yes." [a:c0001] Then left.') == [
        (0, 'He said "yes." [a:c0001]'),
        (0, "Then left."),
    ]
    assert split_sentences("TLS 1.3 is required [a:c0001].") == [
        (0, "TLS 1.3 is required [a:c0001].")
    ]


def test_is_abstention() -> None:
    assert is_abstention("Sorry - INSUFFICIENT evidence in the provided documents.")
    assert not is_abstention("There is sufficient evidence.")


def test_uncited_sentences_lists_exactly_what_would_be_dropped() -> None:
    raw = (
        "Billing handles refunds. They go back [billing:c0000]. Refunds are instant [x:c0009]. "
        "Insufficient evidence in the provided documents"
    )
    assert uncited_sentences(raw, CTX) == ["Billing handles refunds.", "Refunds are instant."]
    _, check = v(raw)
    assert check.dropped_sentences == len(uncited_sentences(raw, CTX))
    assert uncited_sentences("All good [billing:c0000].", CTX) == []


def test_one_citation_covers_only_the_sentence_it_ends() -> None:
    answer, check = v("Bank transfers need an annual contract. Cards are accepted [billing:c0000].")
    assert answer.text == "Cards are accepted [billing:c0000]."
    assert check.dropped_sentences == 1
