"""Docling single-parse tests (FT dataset rows + RAG chunks, no network)."""

import io
import json
import mimetypes
import os
import zipfile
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
    parse_document,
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

# Pins the deliberate parse-to-text decisions: tables and inline markers
# flow through as plain text (see the docling_parse module docstring).
REAL_RUNBOOK = (
    Path(__file__).parents[3] / "corpus/runbooks/escalation/bts-failure-escalation-criteria.md"
)

# Toy binary fixtures for the converter formats. All are valid minimal
# documents that docling parses offline (no models, no network); the
# DOCX/PDF bytes are hand-built so the fixtures stay reviewable, the
# PPTX needs python-pptx (a docling-slim[format-pptx] dependency, so
# guaranteed installed) to assemble a loadable OOXML package.
DOCX_TEXT = "Escalate when BTS is down for more than 4 hours."
HTML_TEXT = "Escalate when BTS is down for more than 4 hours."
PPTX_TEXT = "Escalate when BTS is down for more than 4 hours."
PDF_TEXT = "Escalate when BTS is down for more than 4 hours."


def make_docx() -> bytes:
    """Minimal valid OOXML package: one paragraph."""
    document_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body><w:p><w:r><w:t>{DOCX_TEXT}</w:t></w:r></w:p></w:body></w:document>"
    ).encode()
    content_types = (
        b'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        b'<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        b'<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        b'<Default Extension="xml" ContentType="application/xml"/>'
        b'<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        b"</Types>"
    )
    rels = (
        b'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        b'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        b'<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
        b"</Relationships>"
    )
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("[Content_Types].xml", content_types)
        archive.writestr("_rels/.rels", rels)
        archive.writestr("word/document.xml", document_xml)
    return buffer.getvalue()


def make_pptx() -> bytes:
    from pptx import Presentation

    presentation = Presentation()
    slide = presentation.slides.add_slide(presentation.slide_layouts[1])  # title + content
    slide.shapes.title.text = "Runbook Title"
    slide.placeholders[1].text = PPTX_TEXT
    buffer = io.BytesIO()
    presentation.save(buffer)
    return buffer.getvalue()


def make_pdf() -> bytes:
    """Minimal valid single-page PDF with one text-showing operator."""
    stream = f"BT /F1 12 Tf 72 720 Td ({PDF_TEXT}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    return _assemble_pdf(objects)


def make_scanned_pdf() -> bytes:
    """Minimal valid single-page PDF with no text: a painted rectangle
    stands in for a scanned page image. Docling's model-free native PDF
    pipeline has no OCR, so the page opens, records zero text cells, and
    the conversion still reports SUCCESS — the silent empty-parse case
    the seed-level zero-chunk check exists for.
    """
    stream = b"1 1 1 rg 72 72 468 576 re f"
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << >> >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
    ]
    return _assemble_pdf(objects)


def _assemble_pdf(objects: list[bytes]) -> bytes:
    out = io.BytesIO()
    out.write(b"%PDF-1.4\n")
    offsets = []
    for number, obj in enumerate(objects, start=1):
        offsets.append(out.tell())
        out.write(f"{number} 0 obj\n".encode() + obj + b"\nendobj\n")
    xref_at = out.tell()
    out.write(f"xref\n0 {len(objects) + 1}\n".encode())
    out.write(b"0000000000 65535 f \n")
    for offset in offsets:
        out.write(f"{offset:010d} 00000 n \n".encode())
    out.write(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_at}\n%%EOF\n".encode()
    )
    return out.getvalue()


def make_html() -> bytes:
    return b"<html><body><h1>Alarm Triage</h1>" + f"<p>{HTML_TEXT}</p>".encode() + b"</body></html>"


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


def test_parse_markdown_keeps_html_blocks_as_text():
    """HTML blocks flow through as text instead of being dropped."""
    document = parse_markdown("core.md", b"# H\n\n<div>embedded html</div>\n\npara\n")

    assert "<div>embedded html</div>" in [item.text for item in document.texts]


@pytest.mark.parametrize(
    ("filename", "content", "expected_text"),
    [
        ("manual.html", make_html(), HTML_TEXT),
        ("manual.docx", make_docx(), DOCX_TEXT),
        ("manual.pptx", make_pptx(), PPTX_TEXT),
        ("manual.pdf", make_pdf(), PDF_TEXT),
    ],
)
def test_parse_document_converts_non_markdown_formats(filename, content, expected_text):
    """PDF/DOCX/HTML/PPTX parse into DoclingDocuments via the converter."""
    document = parse_document(filename, content)

    texts = [item.text for item in document.texts]
    assert expected_text in texts
    # The single parse feeds both consumers, like the markdown path.
    assert rag_chunks(document)
    assert ft_dataset_rows(document, domain="ran")


def test_parse_document_routes_markdown_through_parse_markdown():
    """The .md path keeps its pinned adapter: identical documents."""
    assert (
        parse_document("core.md", MARKDOWN).export_to_markdown()
        == parse_markdown("core.md", MARKDOWN).export_to_markdown()
    )


def test_parse_document_rejects_unsupported_extensions():
    with pytest.raises(ValueError, match="core/notes.txt has an unsupported extension"):
        parse_document("core/notes.txt", b"plain text")


def test_parse_document_scanned_pdf_parses_green_but_yields_no_chunks():
    """Pins why the seed-level zero-chunk check exists: a scanned/image-only
    PDF converts with SUCCESS and an empty document — docling's model-free
    native pipeline has no OCR, so nothing raises at parse time."""
    document = parse_document("vendor/scan.pdf", make_scanned_pdf())

    assert [item.text for item in document.texts] == []
    assert rag_chunks(document) == []


@pytest.mark.parametrize("status_name", ["PARTIAL_SUCCESS", "FAILURE"])
def test_parse_document_raises_when_conversion_is_not_a_full_success(monkeypatch, status_name):
    """A PARTIAL_SUCCESS conversion (some page backends failed) must not be
    ingested as a complete document; docling's ``convert`` only raises on
    FAILURE, so the status check in parse_document is what catches it."""
    from docling.datamodel.base_models import ConversionStatus

    class FakeResult:
        status = getattr(ConversionStatus, status_name)
        document = parse_markdown("unused.md", b"# unused\n")

    class FakeConverter:
        def convert(self, _stream):
            return FakeResult()

    monkeypatch.setattr("bootstrap.docling_parse._converter", FakeConverter())

    with pytest.raises(ValueError, match=f"vendor/manual.pdf.*{status_name.lower()}"):
        parse_document("vendor/manual.pdf", make_pdf())


def test_rag_chunks_count_tokens_with_the_injected_tokenizer():
    """Chunk boundaries follow the tokenizer, not whitespace splitting."""
    from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    # Offline in-memory tokenizer: hyphenated identifiers count as two
    # tokens (subword-style), unlike the whitespace fallback.
    word_level = Tokenizer(models.WordLevel(vocab={"[UNK]": 0}, unk_token="[UNK]"))
    word_level.pre_tokenizer = pre_tokenizers.Split(pattern="-", behavior="isolated")
    fast = PreTrainedTokenizerFast(tokenizer_object=word_level)
    tokenizer = HuggingFaceTokenizer(tokenizer=fast, max_tokens=6)

    document = parse_markdown(
        "identifiers.md", b"# Heading\n\ngnb-1 gnb-2 gnb-3 gnb-4 gnb-5 gnb-6\n"
    )
    chunks = rag_chunks(document, max_tokens=6, tokenizer=tokenizer)

    # Whitespace counting would fit all six identifiers in one chunk of
    # six words; the tokenizer sees twelve tokens and must split.
    assert len(chunks) > 1
    assert all(len(chunk.split()) <= 6 for chunk in chunks)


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


def test_rag_chunks_merge_undersized_sections_with_headings():
    """Short sections within max_tokens merge into one heading-preserved chunk."""
    chunks = rag_chunks(make_document())

    assert len(chunks) == 1
    chunk = chunks[0]
    assert "Runbook title" in chunk
    assert "Intro paragraph." in chunk
    assert "Section A" in chunk
    assert "Detail one under section A." in chunk
    assert "Detail two under section A." in chunk
    assert "item one" in chunk


def test_rag_chunks_preserve_headings_on_split_and_respect_max_tokens():
    markdown = b"# Heading\n\n" + b" ".join(b"word" for _ in range(40)) + b"\n"
    chunks = rag_chunks(parse_markdown("big.md", markdown), max_tokens=8)

    assert len(chunks) > 1
    assert all(len(chunk.split()) <= 8 for chunk in chunks)
    assert all(chunk.startswith("Heading\n") for chunk in chunks)
    body_words = [token for chunk in chunks for token in chunk.splitlines()[1].split()]
    assert body_words == ["word"] * 40  # nothing lost


def test_vendor_tac_runbook_preserves_section_headings_and_sla_expression():
    """Regression pin: Escalation within the vendor heading survives chunking
    and 'SLA + 1 hour' is not parsed as a bullet list item."""
    tac_path = Path(__file__).parents[3] / "corpus/runbooks/escalation/vendor-tac-engagement.md"
    document = parse_markdown("escalation/vendor-tac-engagement.md", tac_path.read_bytes())
    chunks = rag_chunks(document)
    joined = "\n\n".join(chunks)

    assert "Escalation within the vendor" in joined
    assert "Severity assignment" in joined
    assert "SLA + 1 hour (S1: +30 minutes)" in joined
    assert "\n- 1 hour (S1: +30 minutes)" not in joined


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


def test_chunk_filenames_of_non_markdown_sources_carry_md_extension():
    """Chunk bodies are markdown-ish text; a .pdf chunk name would route
    the text chunk into OGX's PDF parser."""
    assert (
        chunk_filename("vendor/manual.pdf", 0, "a1b2c3d4")
        == f"vendor/manual{CHUNK_FILENAME_INFIX}0000-a1b2c3d4.md"
    )
    assert (
        chunk_filename("vendor/manual.docx", 3, "deadbeef")
        == f"vendor/manual{CHUNK_FILENAME_INFIX}0003-deadbeef.md"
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
