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
"""

import json
import logging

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
# Chunk-qualified filename ("ran/gnb.md#chunk-0001"): one OGX file per
# HybridChunker chunk, so embedding units align with the single parse.
CHUNK_FILENAME_INFIX = "#chunk-"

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
    headings, paragraphs, list items, and fenced code blocks. This is the
    single parse every downstream consumer (FT dataset, RAG chunks)
    derives from.
    """
    document = DoclingDocument(name=filename)
    heading_level: int | None = None
    in_list_item = False
    for token in _md_parser.parse(content.decode("utf-8")):
        token_type = token.type
        if token_type == "heading_open":
            heading_level = int(token.tag[1])
        elif token_type == "heading_close":
            heading_level = None
        elif token_type == "list_item_open":
            in_list_item = True
        elif token_type == "list_item_close":
            in_list_item = False
        elif token_type == "fence":
            document.add_code(token.content)
        elif token_type == "inline":
            text = token.content.strip()
            if not text:
                continue
            if heading_level is not None:
                document.add_heading(text, level=heading_level)
            elif in_list_item:
                document.add_text(label=DocItemLabel.LIST_ITEM, text=text)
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


def chunk_filename(filename: str, index: int) -> str:
    """OGX filename for chunk ``index`` of source ``filename``."""
    return f"{filename}{CHUNK_FILENAME_INFIX}{index:04d}"


def domain_for(filename: str) -> str:
    """Corpus domain from the S3 key structure (``ran/gnb.md`` -> ``ran``)."""
    first_segment = filename.split("/")[0]
    return first_segment if "/" in filename else DEFAULT_DOMAIN


def ft_dataset_jsonl(rows: list[dict]) -> bytes:
    """Serialize FT dataset rows as JSONL for upload to S4."""
    return "".join(json.dumps(row) + "\n" for row in rows).encode("utf-8")
