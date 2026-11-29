"""File loaders -> :class:`DocumentIn`. Deterministic: sorted traversal, slug ids from paths.

Markdown files may start with YAML front matter. ``title`` and ``trust`` map to the
document fields; any other scalar key becomes metadata. The front matter is removed from
the text, so chunk offsets and evidence quotes refer to the content only::

    ---
    trust: community
    team: support
    ---
    # Community tips
"""

import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import yaml

from hybrid_rag.domain.models import DocumentIn, Metadata

TEXT_SUFFIXES = {".md", ".markdown", ".txt", ".rst"}
_MD_TITLE = re.compile(r"^#[ \t]+(.+?)[ \t]*#*[ \t]*$", re.MULTILINE)
_FRONT_MATTER = re.compile(r"\A---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|\Z)", re.DOTALL)
_SCALARS = (str, int, float, bool)


class FrontMatterError(ValueError):
    pass


def split_front_matter(text: str, source: str) -> tuple[dict[str, Any], str]:
    """(front matter, remaining text). Text without front matter is returned unchanged."""
    m = _FRONT_MATTER.match(text)
    if m is None:
        return {}, text
    try:
        data = yaml.safe_load(m.group(1)) or {}
    except yaml.YAMLError as exc:
        raise FrontMatterError(f"{source}: invalid front matter: {exc}") from exc
    if not isinstance(data, dict):
        raise FrontMatterError(f"{source}: front matter must be a mapping")
    for key, value in data.items():
        if not isinstance(key, str) or not isinstance(value, _SCALARS):
            raise FrontMatterError(f"{source}: front matter values must be scalars ({key!r})")
    return data, text[m.end() :]


def slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9._-]+", "-", value.lower()).strip("-._")
    return (slug or "doc")[:128]


def _read_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover - optional extra
        raise RuntimeError("PDF ingestion needs `pip install hybrid-rag[pdf]`") from exc
    reader = PdfReader(str(path))
    return "\n\n".join((page.extract_text() or "") for page in reader.pages)


def load_file(path: Path, root: Path | None = None, metadata: Metadata | None = None) -> DocumentIn:
    suffix = path.suffix.lower()
    if suffix in TEXT_SUFFIXES:
        text = path.read_text(encoding="utf-8")
        mime = "text/markdown" if suffix in {".md", ".markdown"} else "text/plain"
    elif suffix == ".pdf":
        text, mime = _read_pdf(path), "application/pdf"
    else:
        raise ValueError(f"unsupported file type: {path}")
    rel = path.relative_to(root) if root else Path(path.name)
    front: dict[str, Any] = {}
    if mime == "text/markdown":
        front, text = split_front_matter(text, rel.as_posix())
    m = _MD_TITLE.search(text) if mime == "text/markdown" else None
    title = front.pop("title", None)
    trust = front.pop("trust", "official")
    return DocumentIn(
        doc_id=slugify(str(rel.with_suffix("")).replace("\\", "/").replace("/", "--")),
        title=str(title)
        if title
        else (m.group(1).strip() if m else path.stem.replace("_", " ").replace("-", " ")),
        text=text,
        source_uri=rel.as_posix(),
        mime_type=mime,
        metadata={**dict(metadata or {}), **front},
        trust=trust,
    )


def iter_files(paths: Iterable[Path]) -> list[tuple[Path, Path | None]]:
    """Expand directories recursively. Returns (file, root) pairs in a stable order."""
    out: list[tuple[Path, Path | None]] = []
    for p in paths:
        if p.is_dir():
            suffixes = TEXT_SUFFIXES | {".pdf"}
            files = sorted(f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in suffixes)
            out.extend((f, p) for f in files)
        else:
            out.append((p, None))
    return out


def load_paths(paths: Iterable[Path], metadata: Metadata | None = None) -> list[DocumentIn]:
    return [load_file(f, root, metadata) for f, root in iter_files(paths)]
