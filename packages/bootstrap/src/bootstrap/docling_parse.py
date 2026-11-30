"""Single Docling parse feeding both the FT dataset and the RAG chunks.

Every corpus document is parsed once into a ``DoclingDocument``
(``parse_markdown``). From that single parse:

- ``ft_dataset_rows`` (Docling ``HierarchicalChunker``) builds the
  structured fine-tuning dataset — ``document`` / ``document_outline`` /
  ``domain`` rows — that the seed job writes to S4 for SDG.
- ``rag_chunks`` (Docling ``HybridChunker``, token-aware) produces the
  embedding units uploaded to OGX, so the RAG embeddings come from the
  same parse instead of an independent path.

The chunker/document model comes from ``docling-core``. The full
``docling`` converter package (torch-based) is deliberately not pulled
into the bootstrap image; ``parse_markdown`` is the only format adapter
and can be swapped for a ``DocumentConverter`` call when non-markdown
sources are added.

Parse-to-text decisions (deliberate, pinned by tests against a real
runbook): markdown tables and inline markers (``**bold**``, `` `code` ``)
flow through as plain text — chunkers and embeddings tolerate them, and
striping them would drop meaning from the runbooks. Raw HTML blocks are
dropped (the corpus is markdown); fenced and indented code blocks are
kept as code items.
"""

import hashlib
import json
import logging
import os

from docling_core.transforms.chunker import HierarchicalChunker, HybridChunker
from docling_core.transforms.chunker.tokenizer.base import BaseTokenizer
from docling_core.types.doc import DocItemLabel, DoclingDocument
from markdown_it import MarkdownIt

logger = logging.getLogger(__name__)

# S3 key of the FT dataset consumed by the SDG notebook (single producer:
# the seed job; single consumer: notebooks/sdg/knowledge_tuning.ipynb).
FT_DATASET_S3_KEY = "sdg/ft_dataset.jsonl"
DEFAULT_CHUNK_MAX_TOKENS = 512
DEFAULT_DOMAIN = "general"
# Chunk-qualified filename ("ran/gnb#chunk-0000-1a2b3c4d.md", 0-based
# index): one OGX file per HybridChunker chunk, so embedding units align
# with the single parse. The suffix lives in the stem so the name keeps
# its ``.md`` extension — OGX routes file processing by type and its
# docling processor derives the format from the filename extension, so a
# suffix appended after ``.md`` breaks ingestion. The content digest
# makes the identity content-aware: an edited chunk gets a new name and
# is re-ingested instead of being skipped as "already attached".
CHUNK_FILENAME_INFIX = "#chunk-"
CHUNK_DIGEST_LENGTH = 8

_md_parser = MarkdownIt("commonmark")


class WordTokenizer(BaseTokenizer):
    """Deterministic offline tokenizer: ~1 token per whitespace word.

    Keeps HybridChunker token-aware without a network-fetched HuggingFace
    tokenizer; swap in a ``HuggingFaceTokenizer`` (docling-core[chunking])
    matched to the embedding model when online token counts are required.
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
            # Deliberate drop, see module docstring.
            logger.debug("dropping html_block in %s", filename)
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


def rag_chunks(document: DoclingDocument, max_tokens: int = DEFAULT_CHUNK_MAX_TOKENS) -> list[str]:
    """HybridChunker token-aware chunk texts for embedding."""
    chunker = HybridChunker(tokenizer=WordTokenizer(max_tokens=max_tokens), max_tokens=max_tokens)
    return [chunk.text for chunk in chunker.chunk(document)]


def chunk_digest(chunk_text: str) -> str:
    """Short content digest for chunk identity (not a security hash)."""
    digest = hashlib.sha256(chunk_text.encode("utf-8")).hexdigest()
    return digest[:CHUNK_DIGEST_LENGTH]


def chunk_filename(filename: str, index: int, digest: str) -> str:
    """OGX filename for chunk ``index`` (0-based) of source ``filename``."""
    base, extension = os.path.splitext(filename)
    return f"{base}{CHUNK_FILENAME_INFIX}{index:04d}-{digest}{extension}"


def domain_for(filename: str) -> str:
    """Corpus domain from the S3 key structure (``ran/gnb.md`` -> ``ran``)."""
    first_segment = filename.split("/")[0]
    return first_segment if "/" in filename else DEFAULT_DOMAIN


def ft_dataset_jsonl(rows: list[dict]) -> bytes:
    """Serialize FT dataset rows as JSONL for upload to S4."""
    return "".join(json.dumps(row) + "\n" for row in rows).encode("utf-8")
