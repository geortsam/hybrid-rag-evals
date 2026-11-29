from pathlib import Path

from hybrid_rag.ingestion.loaders import load_paths, slugify
from hybrid_rag.text import normalize_text, sha256_hex, word_tokens


def test_normalize_text() -> None:
    raw = "\n\nCafé line  \r\nsecond\rthird\x00\n\n"
    assert normalize_text(raw) == "Café line\nsecond\nthird"
    assert sha256_hex(normalize_text(raw)) == sha256_hex(normalize_text(normalize_text(raw)))


def test_word_tokens_lowercase_and_split_punctuation() -> None:
    assert word_tokens("Error E-4012: API_key!") == ["error", "e", "4012", "api_key"]


def test_slugify() -> None:
    assert slugify("Billing Guide (v2)") == "billing-guide-v2"
    assert slugify("docs/Billing.v2") == "docs-billing.v2"
    assert slugify("***") == "doc"


def test_load_directory_is_sorted_and_slugged(tmp_path: Path) -> None:
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "Refund Policy.md").write_text("# Refunds\n\nThirty days.", "utf-8")
    (tmp_path / "a.txt").write_text("plain", "utf-8")
    (tmp_path / "ignored.bin").write_bytes(b"\x00")
    docs = load_paths([tmp_path])
    assert [d.doc_id for d in docs] == ["a", "sub--refund-policy"]
    assert docs[1].title == "Refunds"
    assert docs[1].mime_type == "text/markdown"
    assert docs[1].source_uri == "sub/Refund Policy.md"
    assert docs[0].title == "a"
