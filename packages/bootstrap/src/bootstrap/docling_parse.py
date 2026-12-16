"""Single Docling parse feeding both the FT dataset and the RAG chunks.

Every corpus document is parsed once into a ``DoclingDocument``
(``parse_document``): markdown through the ``parse_markdown`` adapter,
every other supported format (PDF, DOCX, HTML, PPTX) through docling's
``DocumentConverter``. From that single parse:

- ``ft_dataset_rows`` (Docling ``HierarchicalChunker``) builds the
  structured fine-tuning dataset — ``document`` / ``document_outline`` /
  ``domain`` rows — that the seed job writes to S4 for SDG.
- ``rag_chunks`` (Docling ``HybridChunker``, token-aware) produces the
  embedding units uploaded to OGX, so the RAG embeddings come from the
  same parse instead of an independent path.

The converter comes from ``docling-slim`` with per-format extras — no
torch, no OCR/layout models, so the bootstrap image stays CPU-slim. PDFs
parse through the model-free ``NativePdfPipeline`` (native text cells,
no reading order or table structure); DOCX/HTML/PPTX are digital-born
and parse fully, tables included, without any model.

Parse-to-text decisions (deliberate, pinned by tests against a real
runbook): markdown tables and inline markers (``**bold**``, `` `code` ``)
flow through as plain text — the chunkers' table serialization drops
column-header text from chunk bodies, so structuring a markdown table
as a table item would lose meaning the runbooks carry. Raw HTML blocks
inside markdown also flow through as text; fenced and indented code
blocks are kept as code items.
"""

import hashlib
import io
import json
import logging
import os

from docling_core.transforms.chunker import HierarchicalChunker, HybridChunker
from docling_core.transforms.chunker.tokenizer.base import BaseTokenizer
from docling_core.types.doc import DocItemLabel, DoclingDocument
from markdown_it import MarkdownIt

logger = logging.getLogger(__name__)

# FT dataset key: single producer (the seed job), single consumer (the
# SDG stage).
FT_DATASET_S3_KEY = "sdg/ft_dataset.jsonl"
DEFAULT_CHUNK_MAX_TOKENS = 512
DEFAULT_DOMAIN = "general"
# Chunk-qualified filename ("ran/gnb#chunk-0000-1a2b3c4d.md", 0-based
# index): one OGX file per HybridChunker chunk. The suffix lives in the
# stem — OGX derives the format from the filename extension, so a suffix
# after ``.md`` breaks ingestion. The content digest gives an edited
# chunk a new name so it is re-ingested instead of skipped.
CHUNK_FILENAME_INFIX = "#chunk-"
CHUNK_DIGEST_LENGTH = 8
# Format dispatch: markdown goes through ``parse_markdown`` (behavior
# pinned by tests), everything else through the docling converter. This
# is the ingest allowlist shared by the upload and seed paths.
MARKDOWN_EXTENSIONS = (".md",)
CONVERTER_EXTENSIONS = (".pdf", ".docx", ".html", ".pptx")
INGESTED_EXTENSIONS = MARKDOWN_EXTENSIONS + CONVERTER_EXTENSIONS

_md_parser = MarkdownIt("commonmark")
_converter = None


class WordTokenizer(BaseTokenizer):
    """Deterministic offline tokenizer: ~1 token per whitespace word.

    The fallback when a HuggingFace tokenizer cannot be loaded (no
    egress to the Hub); ``hf_chunk_tokenizer`` is the online path.
    """

    max_tokens: int

    def count_tokens(self, text: str) -> int:
        """Get number of tokens for given text."""
        return len(text.split())

    def get_max_tokens(self) -> int:
        """Get maximum number of tokens allowed."""
        return self.max_tokens

    def get_tokenizer(self) -> object:
        """Token-count callable for semchunk's oversized-chunk splitting."""
        return self.count_tokens


def hf_chunk_tokenizer(model_name: str, max_tokens: int) -> BaseTokenizer:
    """HuggingFace tokenizer for chunk token counting.

    Downloads only the tokenizer files (never model weights) of
    ``model_name`` on first use, then serves from the local HF cache.
    Raises whatever ``AutoTokenizer.from_pretrained`` raises when the
    model is unknown or unreachable — callers decide on a fallback.
    """
    from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer

    return HuggingFaceTokenizer.from_pretrained(model_name=model_name, max_tokens=max_tokens)


def parse_markdown(filename: str, content: bytes) -> DoclingDocument:
    """Parse a markdown source once into a DoclingDocument.

    Maps the commonmark token stream onto the DoclingDocument DSL:
    headings, paragraphs, (nested) list items, and fenced or indented
    code blocks. This is the single parse every downstream consumer (FT
    dataset, RAG chunks) derives from.
    """
    document = DoclingDocument(name=filename)
    try:
        markdown_text = content.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError(f"corpus object {filename} is not valid UTF-8") from error
    heading_level: int | None = None
    # Stack of open list groups (innermost last); inline content inside
    # any nesting depth becomes a list item of the innermost group.
    list_groups: list = []
    for token in _md_parser.parse(markdown_text):
        token_type = token.type
        if token_type == "heading_open":
            heading_level = int(token.tag[1])
        elif token_type == "heading_close":
            heading_level = None
        elif token_type in ("bullet_list_open", "ordered_list_open"):
            parent = list_groups[-1] if list_groups else None
            list_groups.append(document.add_list_group(parent=parent))
        elif token_type in ("bullet_list_close", "ordered_list_close"):
            list_groups.pop()
        elif token_type in ("fence", "code_block"):
            document.add_code(token.content)
        elif token_type == "html_block":
            # Flow through as text, see module docstring.
            html_text = token.content.strip()
            if html_text:
                document.add_text(label=DocItemLabel.PARAGRAPH, text=html_text)
        elif token_type == "inline":
            text = token.content.strip()
            if not text:
                continue
            if heading_level is not None:
                document.add_heading(text, level=heading_level)
            elif list_groups:
                document.add_list_item(text, parent=list_groups[-1])
            else:
                document.add_text(label=DocItemLabel.PARAGRAPH, text=text)
    return document


def _document_converter():
    """Process-wide DocumentConverter (model-free; see module docstring).

    PDF is pinned to the ``NativePdfPipeline`` because the default
    ``StandardPdfPipeline`` needs torch layout/tablestructure models.
    Every other supported format keeps its docling default backend.
    """
    global _converter
    if _converter is None:
        from docling.datamodel.base_models import InputFormat
        from docling.document_converter import DocumentConverter, FormatOption
        from docling.pipeline.native_pdf_pipeline import NativePdfPipeline

        default_pdf_backend = DocumentConverter().format_to_options[InputFormat.PDF].backend
        _converter = DocumentConverter(
            format_options={
                InputFormat.PDF: FormatOption(
                    pipeline_cls=NativePdfPipeline, backend=default_pdf_backend
                )
            }
        )
    return _converter


def parse_document(filename: str, content: bytes) -> DoclingDocument:
    """Parse any supported corpus document into a DoclingDocument.

    Markdown keeps the ``parse_markdown`` adapter (pinned behavior);
    PDF/DOCX/HTML/PPTX go through docling's ``DocumentConverter``. The
    extension dispatch must stay in sync with ``INGESTED_EXTENSIONS`` —
    callers only hand over files matching it.
    """
    if filename.lower().endswith(MARKDOWN_EXTENSIONS):
        return parse_markdown(filename, content)
    if not filename.lower().endswith(CONVERTER_EXTENSIONS):
        raise ValueError(
            f"corpus object {filename} has an unsupported extension "
            f"(supported: {', '.join(INGESTED_EXTENSIONS)})"
        )
    from docling.datamodel.base_models import ConversionStatus, DocumentStream

    result = _document_converter().convert(
        DocumentStream(name=filename, stream=io.BytesIO(content))
    )
    if result.status != ConversionStatus.SUCCESS:
        # ``convert`` already raises on FAILURE (raises_on_error default);
        # this catches PARTIAL_SUCCESS, where some page backends failed and
        # docling still returns the pages that parsed. Ingesting that as a
        # complete document would silently drop the failed pages' content.
        raise ValueError(
            f"corpus object {filename} parsed only partially "
            f"(docling status {result.status.value}); refusing to ingest "
            f"an incomplete document"
        )
    return result.document


def ft_dataset_rows(document: DoclingDocument, domain: str) -> list[dict]:
    """HierarchicalChunker output as SDG seed rows.

    One row per chunk: the chunk text (``document``), the heading path
    leading to it (``document_outline``), and the corpus domain
    (``domain``) — the columns the SDG Hub knowledge-infusion flows
    expect.
    """
    rows = []
    for chunk in HierarchicalChunker().chunk(document):
        headings = list(getattr(chunk.meta, "headings", None) or [])
        rows.append(
            {
                "document": chunk.text,
                "document_outline": " > ".join(headings) or document.name,
                "domain": domain,
            }
        )
    return rows


def _format_contextualized_chunk(headings: list[str], text: str) -> str:
    """Format a chunk with its heading hierarchy prefix."""
    if not headings:
        return text
    prefix = "\n".join(headings)
    return f"{prefix}\n{text}" if text else prefix


def _append_chunk_under_headings(
    current: str,
    previous_headings: list[str],
    headings: list[str],
    text: str,
) -> str:
    """Append a subsequent chunk to ``current``, emitting only newly entered headings."""
    shared = 0
    for prev, curr in zip(previous_headings, headings, strict=False):
        if prev == curr:
            shared += 1
        else:
            break
    new_headings = headings[shared:]
    addition = _format_contextualized_chunk(new_headings, text)
    if not addition:
        return current
    return f"{current}\n\n{addition}"


def rag_chunks(
    document: DoclingDocument,
    max_tokens: int = DEFAULT_CHUNK_MAX_TOKENS,
    tokenizer: BaseTokenizer | None = None,
) -> list[str]:
    """HybridChunker token-aware, heading-contextualized chunk texts for embedding.

    Every emitted chunk preserves its document title and section heading path
    (preventing headingless fragments from losing section semantics), and
    adjacent sections of the same document are merged greedily while the
    combined chunk stays within ``max_tokens``.

    ``tokenizer`` defaults to the offline ``WordTokenizer``; the seed
    job passes a ``HuggingFaceTokenizer`` matched to the embedding
    model (``hf_chunk_tokenizer``) when the Hub is reachable.
    """
    effective_tokenizer = tokenizer or WordTokenizer(max_tokens=max_tokens)
    chunker = HybridChunker(tokenizer=effective_tokenizer, max_tokens=max_tokens)
    raw_chunks = list(chunker.chunk(document))
    if not raw_chunks:
        return []

    merged_chunks: list[str] = []
    current_text: str | None = None
    current_headings: list[str] = []

    for chunk in raw_chunks:
        headings = list(getattr(chunk.meta, "headings", None) or [])
        body = chunk.text.strip()
        if not body:
            continue
        standalone = _format_contextualized_chunk(headings, body)
        if effective_tokenizer.count_tokens(standalone) > max_tokens:
            # HybridChunker reserves heading budget when splitting, but if a
            # tiny max_tokens leaves no room for headings, fall back to raw text.
            standalone = body

        if current_text is None:
            current_text = standalone
            current_headings = headings
            continue

        candidate = _append_chunk_under_headings(current_text, current_headings, headings, body)
        if effective_tokenizer.count_tokens(candidate) <= max_tokens:
            current_text = candidate
            current_headings = headings
        else:
            merged_chunks.append(current_text)
            current_text = standalone
            current_headings = headings

    if current_text is not None:
        merged_chunks.append(current_text)
    return merged_chunks


def chunk_digest(chunk_text: str) -> str:
    """Short content digest for chunk identity (not a security hash)."""
    digest = hashlib.sha256(chunk_text.encode("utf-8")).hexdigest()
    return digest[:CHUNK_DIGEST_LENGTH]


def chunk_filename(filename: str, index: int, digest: str) -> str:
    """OGX filename for chunk ``index`` (0-based) of source ``filename``.

    Chunk bodies are the docling markdown-ish serialization, so every
    chunk carries the ``.md`` extension regardless of the source format
    — OGX routes processing by the final extension, and a ``.pdf``
    chunk name would send a text chunk down the PDF parser. Markdown
    sources keep their exact pre-existing names.
    """
    base, extension = os.path.splitext(filename)
    chunk_extension = extension if extension in MARKDOWN_EXTENSIONS else MARKDOWN_EXTENSIONS[0]
    return f"{base}{CHUNK_FILENAME_INFIX}{index:04d}-{digest}{chunk_extension}"


def domain_for(filename: str) -> str:
    """Corpus domain from the S3 key structure (``ran/gnb.md`` -> ``ran``)."""
    first_segment = filename.split("/")[0]
    return first_segment if "/" in filename else DEFAULT_DOMAIN


def ft_dataset_jsonl(rows: list[dict]) -> bytes:
    """Serialize FT dataset rows as JSONL for upload to S4."""
    return "".join(json.dumps(row) + "\n" for row in rows).encode("utf-8")
