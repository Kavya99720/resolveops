"""Split the DemoMart policy documents into chunks that can be searched.

Plain Python plus the yaml library. One chunk is one "## " section of a
document; a long section is split on blank lines, never inside a paragraph.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import yaml

# services/agent/rag/chunker.py -> repo root is three folders up.
DEFAULT_DOCS_DIR = Path(__file__).resolve().parents[3] / "policies" / "docs"

# A section with more words than this is split into several chunks.
MAX_SECTION_WORDS = 180

REQUIRED_FIELDS = ("doc_id", "title", "version")

# Lines containing this text are dropped: they are not useful to search.
FICTIONAL_MARKER = "fictional demo policy"


@dataclass(frozen=True)
class Chunk:
    """One searchable piece of a policy document."""

    chunk_id: str  # for example "delivered-not-received#claim-window" (+ "-2", "-3")
    doc_id: str
    title: str
    section: str
    version: str
    text: str  # first line is "<title> - <section>", then the section body


def _word_count(text: str) -> int:
    """Count the words in a piece of text."""
    return len(text.split())


def _slugify(heading: str) -> str:
    """Turn a heading into a lowercase id part, for example 'Claim window' -> 'claim-window'."""
    slug = re.sub(r"[^a-z0-9]+", "-", heading.lower()).strip("-")
    return slug or "section"


def _split_front_matter(text: str, name: str) -> tuple[dict[str, str], str]:
    """Return (front-matter fields, body). Raise ValueError if it is missing or incomplete."""
    lines = text.split("\n")
    if lines[0].strip() != "---":
        raise ValueError(f"{name}: no front matter (the file must start with '---')")
    end = next((i for i in range(1, len(lines)) if lines[i].strip() == "---"), None)
    if end is None:
        raise ValueError(f"{name}: front matter is not closed with '---'")
    try:
        data = yaml.safe_load("\n".join(lines[1:end]))
    except yaml.YAMLError as error:
        raise ValueError(f"{name}: front matter is not valid YAML: {error}") from error
    if not isinstance(data, dict):
        raise ValueError(f"{name}: front matter must be 'key: value' lines")

    meta: dict[str, str] = {}
    for field in REQUIRED_FIELDS:
        value = data.get(field)
        if value is None or not str(value).strip():
            raise ValueError(f"{name}: front matter is missing '{field}'")
        meta[field] = str(value).strip()
    return meta, "\n".join(lines[end + 1 :])


def _split_sections(body: str, name: str) -> list[tuple[str, str]]:
    """Split the body on '## ' headings into (heading, section text) pairs."""
    sections: list[tuple[str, str]] = []
    heading: str | None = None
    lines: list[str] = []

    def finish() -> None:
        if heading is None:
            return
        section_text = "\n".join(lines).strip()
        if not heading or not section_text:
            raise ValueError(f"{name}: section '{heading}' has no heading text or no body")
        sections.append((heading, section_text))

    for line in body.split("\n"):
        if FICTIONAL_MARKER in line.lower():
            continue
        if line.startswith("## "):
            finish()
            heading, lines = line[3:].strip(), []
        elif heading is None:
            if line.strip():
                raise ValueError(f"{name}: text found before the first '## ' heading")
        else:
            lines.append(line)
    finish()
    return sections


def _pack_paragraphs(section_text: str) -> list[str]:
    """Return the section as one piece, or several pieces of whole paragraphs.

    Paragraphs are added to a piece until the next one would pass the word
    limit. A single paragraph is never cut, even if it is long.
    """
    if _word_count(section_text) <= MAX_SECTION_WORDS:
        return [section_text]
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", section_text) if p.strip()]
    pieces: list[str] = []
    current: list[str] = []
    words = 0
    for paragraph in paragraphs:
        size = _word_count(paragraph)
        if current and words + size > MAX_SECTION_WORDS:
            pieces.append("\n\n".join(current))
            current, words = [], 0
        current.append(paragraph)
        words += size
    pieces.append("\n\n".join(current))
    return pieces


def _chunks_for_file(path: Path) -> list[Chunk]:
    """Read one markdown file and return its chunks."""
    text = path.read_text(encoding="utf-8-sig")
    meta, body = _split_front_matter(text, path.name)
    chunks: list[Chunk] = []
    for heading, section_text in _split_sections(body, path.name):
        base_id = f"{meta['doc_id']}#{_slugify(heading)}"
        for number, piece in enumerate(_pack_paragraphs(section_text), start=1):
            chunks.append(
                Chunk(
                    chunk_id=base_id if number == 1 else f"{base_id}-{number}",
                    doc_id=meta["doc_id"],
                    title=meta["title"],
                    section=heading,
                    version=meta["version"],
                    text=f"{meta['title']} - {heading}\n{piece}",
                )
            )
    return chunks


def load_policy_chunks(docs_dir: Path = DEFAULT_DOCS_DIR) -> list[Chunk]:
    """Read every .md file in docs_dir (sorted by filename) and return all chunks.

    Raises ValueError if there are no .md files, if a file has no front matter
    or is missing doc_id, title or version, or if two chunks get the same id.
    """
    files = sorted(Path(docs_dir).glob("*.md"), key=lambda p: p.name)
    if not files:
        raise ValueError(f"no .md files found in {docs_dir}")

    chunks: list[Chunk] = []
    seen: set[str] = set()
    for path in files:
        for chunk in _chunks_for_file(path):
            if chunk.chunk_id in seen:
                raise ValueError(f"{path.name}: duplicate chunk_id '{chunk.chunk_id}'")
            seen.add(chunk.chunk_id)
            chunks.append(chunk)
    return chunks
