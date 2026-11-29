"""Text primitives shared by ingestion, lexical search and the offline fakes."""

import hashlib
import re
import unicodedata

_WORD = re.compile(r"\w+", re.UNICODE)

# Only used by offline fakes / overlap metrics - BM25 itself does not drop stopwords
# (matching ParadeDB's default tokenizer).
STOPWORDS = frozenset(
    """a an and are as at be but by can do does for from has have how i if in into is it its
    of on or our so than that the their them then there these they this to was we were what
    when where which who why will with you your""".split()  # noqa: SIM905
)


def normalize_text(text: str) -> str:
    """Canonical form used for hashing, chunk offsets and indexing.

    NFC, ``\\r\\n``/``\\r`` -> ``\\n``, trailing whitespace stripped per line, no NULs,
    leading/trailing blank lines removed. Offsets in :class:`Chunk` index into this string.
    """
    text = unicodedata.normalize("NFC", text).replace("\x00", "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    return text.strip("\n")


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def word_tokens(text: str) -> list[str]:
    """Lowercased unicode word tokens (approximates ParadeDB's ``unicode_words``)."""
    return _WORD.findall(text.lower())


def content_terms(text: str) -> set[str]:
    return {t for t in word_tokens(text) if t not in STOPWORDS}
