"""Docling single-parse tests (FT dataset rows + RAG chunks, no network)."""

import json
import mimetypes
import os
from pathlib import Path

import pytest
from bootstrap.docling_parse import (
    CHUNK_FILENAME_INFIX,
    DEFAULT_DOMAIN,
    chunk_digest,
    chunk_filename,
    domain_for,
    ft_dataset_jsonl,
    ft_dataset_rows,
    parse_markdown,
    rag_chunks,
)

MARKDOWN = (
    b"# Runbook title\n\n"
    b"Intro paragraph.\n\n"
    b"## Section A\n\n"
    b"Detail one under section A.\n\n"
    b"Detail two under section A.\n\n"
    b"- item one\n- item two\n\n"
    b"```python\nprint('code')\n```\n"
)

# A real runbook with a pipe table and inline markers — pins the
# deliberate parse-to-text decisions (tables/markers flow through as
# plain text; see the docling_parse module docstring).
REAL_RUNBOOK = (
    Path(__file__).parents[3] / "corpus/runbooks/escalation/bts-failure-escalation-criteria.md"
)


def make_document():
    return parse_markdown("ran/gnb.md", MARKDOWN)


def test_parse_markdown_maps_headings_paragraphs_lists_and_code():
    from docling_core.types.doc import DocItemLabel

    document = make_document()
    texts = [item.text for item in document.texts]
    assert "Intro paragraph." in texts
    assert "item one" in texts and "item two" in texts
    labels = {item.text: item.label for item in document.texts}
    assert labels["item one"] == DocItemLabel.LIST_ITEM
    headings = [
        item.text
        for item in document.texts
        if item.label in (DocItemLabel.TITLE, DocItemLabel.SECTION_HEADER)
    ]
    assert headings == ["Runbook title", "Section A"]
    assert any("print('code')" in text for text in texts)


def test_parse_markdown_keeps_indented_code_blocks():
    document = parse_markdown("core.md", b"# H\n\n    indented code\n")

    assert any("indented code" in item.text for item in document.texts)


def test_parse_markdown_labels_nested_list_items():
    from docling_core.types.doc import DocItemLabel

    markdown = b"- outer\n  - inner\n"
    document = parse_markdown("core.md", markdown)
    labels = {item.text: item.label for item in document.texts}

    assert labels["outer"] == DocItemLabel.LIST_ITEM
    assert labels["inner"] == DocItemLabel.LIST_ITEM


def test_parse_markdown_raises_clear_error_on_non_utf8():
    with pytest.raises(ValueError, match="core/bad.md is not valid UTF-8"):
        parse_markdown("core/bad.md", b"\xff\xfe\x00")


def test_real_runbook_table_and_markers_survive_as_text():
    """Deliberate decision pin: tables/markers flow through as plain text."""
    document = parse_markdown("escalation/runbook.md", REAL_RUNBOOK.read_bytes())
    chunks = rag_chunks(document)
    joined = "\n".join(chunks)

    assert chunks
    # The pipe table's rows and the inline **bold** marker both survive.
    assert "BTS down for more than 4 hours" in joined
    assert "|" in joined
    assert "**" in joined


def test_ft_rows_carry_document_outline_and_domain():
    rows = ft_dataset_rows(make_document(), domain="ran")

    assert rows
    assert {row["domain"] for row in rows} == {"ran"}
    documents = "\n".join(row["document"] for row in rows)
    assert "Intro paragraph." in documents
    assert "item one" in documents
    outlines = {row["document_outline"] for row in rows}
    assert "Runbook title" in outlines
    assert "Runbook title > Section A" in outlines


def test_ft_rows_fall_back_to_document_name_without_headings():
    document = parse_markdown("plain.md", b"Just one paragraph, no heading.\n")
    rows = ft_dataset_rows(document, domain="core")

    assert rows == [
        {
            "document": "Just one paragraph, no heading.",
            "document_outline": "plain.md",
            "domain": "core",
        }
    ]


def test_rag_chunks_merge_undersized_peers_under_same_heading():
    """Short paragraphs sharing a heading merge into one token-aware chunk."""
    chunks = rag_chunks(make_document())

    assert len(chunks) == 2  # intro, then Section A body + list + code merged
    assert "Intro paragraph." in chunks[0]
    section_a = chunks[1]
    assert "Detail one under section A." in section_a
    assert "Detail two under section A." in section_a
    assert "item one" in section_a


def test_rag_chunks_respect_max_tokens():
    markdown = b"# Heading\n\n" + b" ".join(b"word" for _ in range(40)) + b"\n"
    chunks = rag_chunks(parse_markdown("big.md", markdown), max_tokens=8)

    assert chunks
    assert all(len(chunk.split()) <= 8 for chunk in chunks)
    assert " ".join(chunks).split() == ["word"] * 40  # nothing lost


def test_single_parse_feeds_both_outputs():
    """Both consumers derive from one DoclingDocument instance."""
    document = make_document()

    rows = ft_dataset_rows(document, domain="ran")
    chunks = rag_chunks(document)

    assert rows and chunks
    assert set(chunks[0].split()) & set(rows[0]["document"].split())


def test_domain_and_chunk_filenames():
    assert domain_for("ran/gnb.md") == "ran"
    assert domain_for("alarm-triage/cell-site.md") == "alarm-triage"
    assert domain_for("core.md") == DEFAULT_DOMAIN
    # 0-based index, digest-qualified, extension preserved.
    assert chunk_filename("core.md", 0, "a1b2c3d4") == f"core{CHUNK_FILENAME_INFIX}0000-a1b2c3d4.md"
    assert (
        chunk_filename("ran/gnb.md", 12, "deadbeef")
        == f"ran/gnb{CHUNK_FILENAME_INFIX}0012-deadbeef.md"
    )


def test_chunk_filenames_stay_processable_by_ogx():
    """Regression pin: OGX routes processing by type derived from the name."""
    name = chunk_filename("ran/gnb.md", 3, chunk_digest("any chunk text"))

    assert os.path.splitext(name)[1] == ".md"
    assert mimetypes.guess_type(name) == ("text/markdown", None)


def test_chunk_digest_tracks_content():
    assert chunk_digest("same text") == chunk_digest("same text")
    assert chunk_digest("same text") != chunk_digest("edited text")


def test_ft_dataset_jsonl_roundtrip():
    rows = ft_dataset_rows(make_document(), domain="ran")

    lines = ft_dataset_jsonl(rows).decode("utf-8").splitlines()

    assert len(lines) == len(rows)
    assert [json.loads(line) for line in lines] == rows
