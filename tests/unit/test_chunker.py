"""Unit tests for the policy chunker (reads the real docs, and small temp files)."""

from __future__ import annotations

from pathlib import Path

import pytest

from services.agent.rag.chunker import DEFAULT_DOCS_DIR, Chunk, load_policy_chunks

FRONT_MATTER = '---\ndoc_id: sample\ntitle: Sample title\nversion: "2026-11"\n---\n'


@pytest.fixture
def chunks() -> list[Chunk]:
    """Chunks of the six real policy documents."""
    return load_policy_chunks(DEFAULT_DOCS_DIR)


def _write(folder: Path, name: str, content: str) -> None:
    """Write a small markdown file into a temp folder."""
    (folder / name).write_text(content, encoding="utf-8")


class TestRealDocs:
    """Checks that hold for every chunk made from policies/docs/."""

    def test_chunks_are_found(self, chunks):
        assert len(chunks) > 0

    def test_every_chunk_id_is_unique(self, chunks):
        ids = [c.chunk_id for c in chunks]
        assert len(ids) == len(set(ids))

    def test_running_twice_gives_identical_results(self):
        assert load_policy_chunks(DEFAULT_DOCS_DIR) == load_policy_chunks(DEFAULT_DOCS_DIR)

    def test_every_chunk_has_all_fields(self, chunks):
        for c in chunks:
            assert c.chunk_id and c.doc_id and c.title and c.section
            assert c.version and c.text.strip()

    def test_no_chunk_is_longer_than_250_words(self, chunks):
        assert max(len(c.text.split()) for c in chunks) <= 250

    def test_text_starts_with_title_and_section(self, chunks):
        for c in chunks:
            assert c.text.split("\n", 1)[0] == f"{c.title} - {c.section}"

    def test_fictional_demo_line_is_not_in_any_chunk(self, chunks):
        assert not any("fictional demo policy" in c.text.lower() for c in chunks)

    def test_chunk_id_starts_with_doc_id(self, chunks):
        assert all(c.chunk_id.startswith(f"{c.doc_id}#") for c in chunks)


class TestBadFiles:
    """A broken file must raise a clear ValueError, never be skipped."""

    def test_no_front_matter_raises(self, tmp_path):
        _write(tmp_path, "bad.md", "## Heading\n\nSome text.\n")
        with pytest.raises(ValueError, match="front matter"):
            load_policy_chunks(tmp_path)

    def test_missing_field_raises(self, tmp_path):
        _write(tmp_path, "bad.md", '---\ndoc_id: sample\ntitle: T\n---\n## A\n\nText.\n')
        with pytest.raises(ValueError, match="version"):
            load_policy_chunks(tmp_path)

    def test_empty_folder_raises(self, tmp_path):
        with pytest.raises(ValueError):
            load_policy_chunks(tmp_path)


class TestSplitting:
    """Long sections split on blank lines only."""

    def test_long_section_splits_between_paragraphs(self, tmp_path):
        paragraphs = [" ".join([word] * 100) for word in ("alpha", "beta", "gamma")]
        body = "## Big section\n\n" + "\n\n".join(paragraphs) + "\n"
        _write(tmp_path, "long.md", FRONT_MATTER + body)
        result = load_policy_chunks(tmp_path)
        assert [c.text.split("\n", 1)[1] for c in result] == paragraphs

    def test_split_chunks_get_numbered_ids(self, tmp_path):
        paragraphs = [" ".join([word] * 100) for word in ("alpha", "beta", "gamma")]
        body = "## Big section\n\n" + "\n\n".join(paragraphs) + "\n"
        _write(tmp_path, "long.md", FRONT_MATTER + body)
        ids = [c.chunk_id for c in load_policy_chunks(tmp_path)]
        assert ids == ["sample#big-section", "sample#big-section-2", "sample#big-section-3"]

    def test_short_section_stays_one_chunk(self, tmp_path):
        _write(tmp_path, "short.md", FRONT_MATTER + "## Claim window\n\nSeven days.\n")
        result = load_policy_chunks(tmp_path)
        assert [c.chunk_id for c in result] == ["sample#claim-window"]
