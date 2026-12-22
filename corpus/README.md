# Corpus

The corpus seeds the pre-seeded vector store, SDG generation, and the
RAG evaluation set — one corpus, three consumers (per the architecture
spec). All sources land in S4 and are ingested by the seed job's single
Docling parse. The domain is the first path segment *after* the S4
prefix: `corpus/ran/gnb.md` → `ran`, `corpus/3gpp/<id>.md` → `3gpp`,
`documents/core/x.md` → `core`.

## Composition (what the pipeline actually ingests)

| Source | Documents | How it gets into S4 |
|--------|-----------|---------------------|
| Synthetic operator-style runbooks | 10 | **In this repo** (`runbooks/`) → `python -m bootstrap upload-corpus` (runs in the bootstrap job) |
| GSMA telecom-standards subsets | `corpus.gsma.perSource` per source (default 5) | `python -m bootstrap fetch-gsma` — pulls markdown twins from the HuggingFace mirrors [GSMA/3GPP](https://huggingface.co/datasets/GSMA/3GPP), [GSMA/etsi](https://huggingface.co/datasets/GSMA/etsi), [GSMA/oran](https://huggingface.co/datasets/GSMA/oran), [GSMA/itu](https://huggingface.co/datasets/GSMA/itu) plus rows of [GSMA/Telco-Common-Corpus](https://huggingface.co/datasets/GSMA/Telco-Common-Corpus) |
| Proprietary operator documents | any | S4 `documents/` prefix → `python -m bootstrap upload-documents <dir>` (or any S3 client) |

Notes on scale: the standards mirrors hold tens of thousands of
documents (the 3GPP mirror alone spans ~17k specs across Rel-8…Rel-20),
so the fetcher always works on a **subset** — a per-source document
limit, and for 3GPP a single release (`GSMA_3GPP_RELEASE`, default
`Rel-19`). Keep it small — every ingested document is chunked and
embedded by the seed job.

Note the seed job ingests *whatever is under the prefixes at seed time*,
not what the latest fetch stored: `fetch-gsma` never prunes, so on a
re-used bucket, lowering `perSource` or narrowing `sources` after an
earlier run leaves the previously stored objects in place and they are
still ingested. Delete stale objects (or use a fresh bucket) to shrink
the corpus.

## Synthetic runbooks

Ten runbooks across the five knowledge domains (two per domain):

| Domain | Runbooks |
|--------|----------|
| Alarm Triage & Incident Response | `RB-ALM-001` cell site outage triage, `RB-ALM-002` transport link degradation |
| IP/Transport Troubleshooting | `RB-IP-TRAN-001` BGP flap recovery, `RB-IP-TRAN-002` MPLS LSP congestion |
| RAN Operations | `RB-RAN-001` gNB high PRB utilization, `RB-RAN-002` O-RU firmware mismatch |
| Core Network (5GC/EPC) | `RB-CORE-001` AMF registration storm, `RB-CORE-002` MME SCTP flapping |
| Escalation & Vendor Coordination | `RB-ESC-001` BTS failure escalation criteria, `RB-ESC-002` vendor TAC engagement |

All runbooks are synthetic and reference a fictional operator (Apache-2.0).
They cross-reference each other by runbook ID, which exercises
multi-document retrieval, and they demonstrate the proprietary-document
ingestion path without shipping proprietary data.

## Proprietary documents (`documents/` prefix)

Operator documents are stored under the S4 `documents/` prefix and
ingested by the same seed job as the demo corpus:

```console
# from a checkout with S4_* env vars set (.env.example):
python -m bootstrap upload-documents path/to/my-docs
```

Organize the tree in domain subdirectories
(`documents/<domain>/<name>.md`) — the first segment becomes the corpus
domain, like `runbooks/`. Uploads are idempotent (ETag vs MD5), so
re-running after edits re-uploads only changed files. The seed
ingests `.md`, `.pdf`, `.docx`, `.html`, and `.pptx` — markdown goes
through the pinned parser, the other formats through the Docling
converter (`INGESTED_EXTENSIONS` in `packages/bootstrap`). Files with
any other extension are skipped with a warning.

## OpenTelemetry documentation

`documents/observability/` contains snapshots of official OpenTelemetry
Markdown pages with source and license attribution. The [NOKA note](documents/observability/opentelemetry-and-open-telco-ai.md)
explains the separate Open Telco AI model used for retrieval. Upload the
tree with `python -m bootstrap upload-documents corpus/documents`.

## GSMA subsets in-cluster

The bootstrap job fetches GSMA subsets when `corpus.gsma.enabled=true`
(default off — the demo stays self-contained without cluster egress to
huggingface.co):

```yaml
corpus:
  gsma:
    enabled: true
    sources: "3gpp,etsi,oran,itu,tcc"
    perSource: 5
    threeGppRelease: "Rel-19"
```

Fetched documents are stored under `corpus/<source>/<doc-id>.md`
(idempotent across re-runs: an object whose ETag matches the content
MD5 is skipped) and flow through the seed job like the runbooks. The
standards mirrors are public but
individually licensed by their SDOs (3GPP/ETSI/O-RAN/ITU terms — check
each dataset card before shipping derived artifacts).

## Loading the corpus

- `python -m bootstrap upload-corpus` uploads `runbooks/*.md` to the
  S4 `corpus/` prefix;
- `python -m bootstrap fetch-gsma` adds GSMA subsets to the same prefix
  (`GSMA_SOURCES` / `GSMA_PER_SOURCE` env knobs);
- the seed job (`python -m bootstrap seed-corpus`, chart `seed.yaml`)
  parses every ingested object (`.md`/`.pdf`/`.docx`/`.html`/`.pptx`)
  under `corpus/` and `documents/`
  with Docling, embeds the HybridChunker chunks into the OGX
  vector store (`OTel-Embedding-109M` by default — see the chart's
  `embedding.*` values —, 768-dim pgvector), and writes
  the HierarchicalChunker output to S4 as the SDG FT dataset
  (`sdg/ft_dataset.jsonl`).
