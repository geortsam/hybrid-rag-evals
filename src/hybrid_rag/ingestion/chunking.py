"""Structure-aware, token-bounded chunking.

Pipeline: markdown sections (heading breadcrumbs) -> blocks (blank-line separated, code
fences kept whole) -> units (sentences, list items, code lines) -> greedy packing into
chunks of at most ``max_tokens`` with unit-granular overlap.

Invariants (enforced by tests):
- every chunk's text is exactly ``normalized_text[char_start:char_end]``;
- ``token_count <= max_tokens`` under the configured tokenizer;
- chunks never cross a section boundary;
- output is a pure function of (text, title, metadata, config): same input, same chunks.

Because chunks are contiguous slices, an imperfect sentence splitter (e.g. on "e.g.")
can only move where a boundary *may* fall - it can never drop or reorder content.
"""

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from hybrid_rag.domain.models import (
    DEFAULT_TENANT,
    Chunk,
    ChunkingConfig,
    Metadata,
    chunk_id_for,
)
from hybrid_rag.ingestion.tokenizers import Tokenizer, get_tokenizer

CHUNKER_VERSION = "1"  # bump to force re-chunking of unchanged documents

_HEADING = re.compile(r"^(#{1,6})[ \t]+(.+?)(?:[ \t]+#+)?[ \t]*$")
_FENCE = re.compile(r"^[ ]{0,3}(```|~~~)")
_SENTENCE_BREAK = re.compile(
    r"(?:(?<=[.!?])|(?<=[.!?][\"')\]]))\s+"  # end of sentence
    r"|\n(?=[ \t]*(?:[-*+][ \t]|\d+[.)][ \t]|\||>))"  # list item, table row, quote line
)
_NON_SPACE = re.compile(r"\S+")


@dataclass(frozen=True, slots=True)
class Span:
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class Section:
    start: int
    end: int
    body_start: int
    path: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _Block:
    span: Span
    is_code: bool


def _lines(text: str, start: int, end: int) -> Iterator[Span]:
    pos = start
    while pos < end:
        nl = text.find("\n", pos, end)
        if nl == -1:
            yield Span(pos, end)
            return
        yield Span(pos, nl)
        pos = nl + 1


def split_sections(text: str, respect_headings: bool = True) -> list[Section]:
    """Split at ATX headings outside code fences. Heading lines stay in their section."""
    if not respect_headings:
        return [Section(0, len(text), 0, ())] if text.strip() else []
    sections: list[Section] = []
    stack: list[str] = []
    cur = Section(0, 0, 0, ())
    in_fence = False
    for line in _lines(text, 0, len(text)):
        raw = text[line.start : line.end]
        if _FENCE.match(raw):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        m = _HEADING.match(raw)
        if not m:
            continue
        sections.append(Section(cur.start, line.start, cur.body_start, cur.path))
        level = len(m.group(1))
        stack = [*stack[: level - 1], m.group(2).strip()]
        cur = Section(line.start, 0, line.end, tuple(stack))
    sections.append(Section(cur.start, len(text), cur.body_start, cur.path))
    # Drop empty preambles and heading-only sections (their title lives on in children's paths).
    return [s for s in sections if s.end > s.body_start and text[s.body_start : s.end].strip()]


def _blocks(text: str, start: int, end: int) -> list[_Block]:
    blocks: list[_Block] = []
    block_start: int | None = None
    block_end = start
    is_code = False
    in_fence = False
    for line in _lines(text, start, end):
        raw = text[line.start : line.end]
        fence = bool(_FENCE.match(raw))
        if not in_fence and not raw.strip():
            if block_start is not None:
                blocks.append(_Block(Span(block_start, block_end), is_code))
                block_start = None
            continue
        if block_start is None:
            block_start, is_code = line.start, fence
        if fence:
            in_fence = not in_fence
        block_end = line.end
    if block_start is not None:
        blocks.append(_Block(Span(block_start, block_end), is_code))
    return blocks


def _trim(text: str, start: int, end: int) -> Span | None:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return Span(start, end) if end > start else None


def _units(text: str, block: _Block) -> list[Span]:
    s, e = block.span.start, block.span.end
    if block.is_code:
        candidates = [_trim(text, ln.start, ln.end) for ln in _lines(text, s, e)]
    else:
        candidates = []
        pos = s
        for m in _SENTENCE_BREAK.finditer(text, s, e):
            candidates.append(_trim(text, pos, m.start()))
            pos = m.end()
        candidates.append(_trim(text, pos, e))
    return [c for c in candidates if c is not None]


def _count(text: str, a: Span, b: Span, tok: Tokenizer) -> int:
    return tok.count(text[a.start : b.end])


def pack(
    units: Sequence[Span], text: str, tok: Tokenizer, max_tokens: int, overlap_tokens: int
) -> list[tuple[int, int]]:
    """Greedy packing. Returns inclusive (first, last) unit index ranges.

    Each unit must already fit in ``max_tokens``. The next chunk re-uses the longest suffix
    of trailing units that fits in ``overlap_tokens`` (and still leaves room for progress).
    """
    out: list[tuple[int, int]] = []
    n = len(units)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and _count(text, units[i], units[j + 1], tok) <= max_tokens:
            j += 1
        out.append((i, j))
        if j == n - 1:
            break
        k = j + 1
        while (
            k - 1 > i
            and _count(text, units[k - 1], units[j], tok) <= overlap_tokens
            and _count(text, units[k - 1], units[j + 1], tok) <= max_tokens
        ):
            k -= 1
        i = k
    return out


def _fit(text: str, span: Span, tok: Tokenizer, max_tokens: int) -> list[Span]:
    """Split a unit that exceeds the budget: by words, then by character windows."""
    if tok.count(text[span.start : span.end]) <= max_tokens:
        return [span]
    pieces: list[Span] = []
    # A UTF-8 char is <= 4 bytes and BPE tokens are >= 1 byte, so this window always fits.
    window = max(1, max_tokens // 4)
    for m in _NON_SPACE.finditer(text, span.start, span.end):
        word = Span(m.start(), m.end())
        if tok.count(text[word.start : word.end]) <= max_tokens:
            pieces.append(word)
        else:
            pieces.extend(
                Span(p, min(p + window, word.end)) for p in range(word.start, word.end, window)
            )
    return [Span(pieces[a].start, pieces[b].end) for a, b in pack(pieces, text, tok, max_tokens, 0)]


def chunk_document(
    *,
    doc_id: str,
    title: str,
    text: str,
    config: ChunkingConfig,
    metadata: Metadata | None = None,
    tokenizer: Tokenizer | None = None,
    tenant: str = DEFAULT_TENANT,
) -> list[Chunk]:
    """Chunk already-normalised text (see :func:`hybrid_rag.text.normalize_text`)."""
    tok = tokenizer or get_tokenizer(config.tokenizer)
    chunks: list[Chunk] = []
    for section in split_sections(text, config.respect_markdown_headings):
        units: list[Span] = []
        for block in _blocks(text, section.start, section.end):
            for unit in _units(text, block):
                units.extend(_fit(text, unit, tok, config.max_tokens))
        for first, last in pack(units, text, tok, config.max_tokens, config.overlap_tokens):
            start, end = units[first].start, units[last].end
            body = text[start:end]
            ordinal = len(chunks)
            chunks.append(
                Chunk(
                    doc_id=doc_id,
                    chunk_id=chunk_id_for(ordinal),
                    ordinal=ordinal,
                    doc_title=title,
                    text=body,
                    char_start=start,
                    char_end=end,
                    token_count=tok.count(body),
                    section_path=section.path,
                    metadata=dict(metadata or {}),
                    tenant=tenant,
                )
            )
    return chunks
