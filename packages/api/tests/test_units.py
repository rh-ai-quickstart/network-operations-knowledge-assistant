"""Unit tests for OGX payload parsing and the session store."""

import math

import pytest
from noka_bff.services.ogx_client import extract_citations, normalize_chunks
from noka_bff.services.sessions import SessionStore

COMPLETED_RESPONSE = {
    "output": [
        {
            "type": "reasoning",
            "content": [],
        },
        {
            "type": "message",
            "content": [
                {
                    "type": "output_text",
                    "annotations": [
                        {
                            "type": "file_citation",
                            "file_citation": {"file_id": "file-1", "quote": "quote A"},
                        },
                        {
                            "type": "file_citation",
                            "file_citation": {"file_id": "file-1", "quote": "quote A"},
                        },
                        {"type": "url_citation", "url": "https://example.com"},
                    ],
                },
                {
                    "type": "output_text",
                    "annotations": [
                        {
                            "type": "file_citation",
                            "file_citation": {
                                "file_id": "file-2",
                                "filename": "bgp-flap-runbook.md",
                            },
                        },
                    ],
                },
            ],
        },
    ]
}


def test_extract_citations_dedupes_and_ignores_other_annotation_types():
    citations = extract_citations(COMPLETED_RESPONSE)
    assert citations == [
        {
            "file_id": "file-1",
            "filename": None,
            "quote": "quote A",
            "score": None,
            "anchor": None,
            "anchors": [],
            "consulted": False,
        },
        {
            "file_id": "file-2",
            "filename": "bgp-flap-runbook.md",
            "quote": None,
            "score": None,
            "anchor": None,
            "anchors": [],
            "consulted": False,
        },
    ]


def test_extract_citations_handles_empty_response():
    assert extract_citations({}) == []


def test_extract_citations_merges_scores_and_quotes_from_file_search_results():
    # Annotations mark what the model cited but omit the relevance score
    # and usually the quote; both come from file_search_call.results
    # (present because the request asks for them via "include").
    response = {
        "output": [
            {
                "type": "file_search_call",
                "results": [
                    {
                        "file_id": "file-1",
                        # Live-sampled chunk shape: "_" separator, no
                        # attributes.source to fall back to.
                        "filename": "escalation_bts-failure-escalation-criteria_chunk-0002-ce8ccd92.md",
                        "score": 4.0,
                        "text": "cell outage recovery procedure",
                    }
                ],
            },
            {
                "type": "message",
                "content": [
                    {
                        "type": "output_text",
                        "annotations": [
                            {"type": "file_citation", "file_citation": {"file_id": "file-1"}}
                        ],
                    }
                ],
            },
        ]
    }

    citations = extract_citations(response)

    assert citations == [
        {
            "file_id": "file-1",
            "filename": "escalation_bts-failure-escalation-criteria.md",
            "quote": "cell outage recovery procedure",
            "score": pytest.approx(1 - math.exp(-4.0)),
            "anchor": None,
            "anchors": [],
            "consulted": False,
        }
    ]


def test_extract_citations_normalizes_bm25_scores_to_relevance():
    # APPENG-7317: OGX file_search scores are unbounded BM25 (observed
    # 1.9-4.0 on live queries), not 0..1 similarities. 1-exp(-score)
    # squashes them into the 0..1 relevance scale the UI badge and
    # _safe_citation assume, reading the live range as a confidence level;
    # scores that carry no relevance meaning (strings, negatives, NaN) drop
    # out instead of failing validation.
    response = {
        "output": [
            {
                "type": "file_search_call",
                "results": [
                    # Live-sampled chunk shape: canonical source path in
                    # attributes, chunk filename with the "_" separator.
                    {
                        "file_id": "file-1",
                        "filename": "3f2d1c50-8a1b-4c9e-9d2f-7e6b5a4c3d21",
                        "score": 3.6,
                        "text": "triage passage",
                        "attributes": {"source": "escalation/bts-failure-escalation-criteria.md"},
                    },
                    {
                        "file_id": "file-2",
                        "filename": "core/amf.md",
                        "score": "high",
                        "text": "amf passage",
                    },
                    {
                        "file_id": "file-3",
                        "filename": "core/lsp.md",
                        "score": -1.2,
                        "text": "lsp passage",
                    },
                    {
                        "file_id": "file-4",
                        "filename": "ran/oru.md",
                        "score": float("nan"),
                        "text": "oru passage",
                    },
                ],
            }
        ]
    }

    citations = extract_citations(response)

    by_file = {citation["file_id"]: citation for citation in citations}
    assert by_file["file-1"]["score"] == pytest.approx(1 - math.exp(-3.6))
    assert by_file["file-2"]["score"] is None
    assert by_file["file-3"]["score"] is None
    assert by_file["file-4"]["score"] is None
    # attributes.source wins over the top-level chunk UUID filename.
    assert by_file["file-1"]["filename"] == "escalation/bts-failure-escalation-criteria.md"


def test_extract_citations_prefers_annotation_quote_and_canonical_document_name():
    # The annotation's quote is the model's own evidence and wins when the
    # chunk contains it (reflowed across the chunk's line breaks); the
    # document name comes from the passage (the seeder's canonical source
    # path), which stays stable across the document's chunks.
    response = {
        "output": [
            {
                "type": "file_search_call",
                "results": [
                    {
                        "file_id": "file-1",
                        "filename": "ip-transport/bgp-flap-recovery.md",
                        "score": 3.0,
                        "text": "Dampen the flapping peer\nfor 30 minutes.",
                    }
                ],
            },
            {
                "type": "message",
                "content": [
                    {
                        "type": "output_text",
                        "annotations": [
                            {
                                "type": "file_citation",
                                "file_citation": {
                                    "file_id": "file-1",
                                    "filename": "ran/gnb.md",
                                    "quote": "the flapping peer for 30 minutes",
                                },
                            }
                        ],
                    }
                ],
            },
        ]
    }

    citations = extract_citations(response)

    assert citations[0]["quote"] == "the flapping peer for 30 minutes"
    assert citations[0]["filename"] == "ip-transport/bgp-flap-recovery.md"
    assert citations[0]["score"] == pytest.approx(1 - math.exp(-3.0))


def test_extract_citations_replaces_unverifiable_annotation_quote_with_chunk_text():
    # A quote the retrieved chunk cannot support is a fabrication signal:
    # the card keeps its citation but shows the chunk's real text instead.
    response = {
        "output": [
            {
                "type": "file_search_call",
                "results": [
                    {
                        "file_id": "file-1",
                        "filename": "ip-transport/bgp-flap-recovery.md",
                        "score": 3.0,
                        "text": "Dampen the flapping peer for 30 minutes.",
                    }
                ],
            },
            {
                "type": "message",
                "content": [
                    {
                        "type": "output_text",
                        "annotations": [
                            {
                                "type": "file_citation",
                                "file_citation": {
                                    "file_id": "file-1",
                                    "filename": "ip-transport/bgp-flap-recovery.md",
                                    "quote": "escalate after 4 hours",
                                },
                            }
                        ],
                    }
                ],
            },
        ]
    }

    citations = extract_citations(response)

    assert citations[0]["quote"] == "Dampen the flapping peer for 30 minutes."
    assert citations[0]["consulted"] is False


def test_extract_citations_keeps_annotation_quote_when_no_passage_exists():
    # OGX may omit file_search results for a cited file: nothing to verify
    # the quote against, so the annotation quote stands.
    response = {
        "output": [
            {
                "type": "message",
                "content": [
                    {
                        "type": "output_text",
                        "annotations": [
                            {
                                "type": "file_citation",
                                "file_citation": {
                                    "file_id": "file-1",
                                    "filename": "ran/gnb.md",
                                    "quote": "annotation quote",
                                },
                            }
                        ],
                    }
                ],
            }
        ]
    }

    citations = extract_citations(response)

    assert citations[0]["quote"] == "annotation quote"


def test_extract_citations_falls_back_to_annotation_file_id():
    # OGX sometimes puts the id on the annotation itself; without the
    # fallback both citations collapse to "" and dedupe onto each other.
    response = {
        "output": [
            {
                "type": "message",
                "content": [
                    {
                        "type": "output_text",
                        "annotations": [
                            {
                                "type": "file_citation",
                                "file_citation": {"filename": "a.md"},
                                "file_id": "file-a",
                            },
                            {
                                "type": "file_citation",
                                "file_citation": {"filename": "b.md"},
                                "file_id": "file-b",
                            },
                        ],
                    }
                ],
            }
        ]
    }

    citations = extract_citations(response)

    assert [citation["file_id"] for citation in citations] == ["file-a", "file-b"]


def test_extract_citations_adds_uncited_retrieved_files():
    # The annotation layer emits one file_citation for the top chunk even
    # when several runbooks grounded the answer; the other retrieved files
    # become citation cards from their best search result.
    response = {
        "output": [
            {
                "type": "file_search_call",
                "results": [
                    {
                        "file_id": "file-1",
                        "filename": "core/amf#chunk-0001-1a2b3c4d.md",
                        "score": 4.0,
                        "text": "amf storm passage",
                        "attributes": {
                            "source": "core/amf-registration-storm.md",
                            "filename": "core_amf-registration-storm_chunk-0001-1a2b3c4d.md",
                        },
                    },
                    {
                        "file_id": "file-2",
                        "filename": "6f2d5b0e-1111-2222-3333-444455556666",
                        "score": 3.0,
                        "text": "lsp congestion passage",
                        "attributes": {
                            "source": "ip-transport/mpls-lsp-congestion.md",
                            "filename": "ip-transport_mpls-lsp-congestion_chunk-0002-5e6f7a8b.md",
                        },
                    },
                    {
                        # Second chunk of the SAME document: one card per
                        # document, so this one must not produce a card.
                        "file_id": "file-2b",
                        "filename": "7a3e6c1f-1111-2222-3333-444455556666",
                        "score": 2.0,
                        "text": "lsp rebalancing passage",
                        "attributes": {
                            "source": "ip-transport/mpls-lsp-congestion.md",
                            "filename": "ip-transport_mpls-lsp-congestion_chunk-0005-9a8b7c6d.md",
                        },
                    },
                    {
                        # Chunk of the ANNOTATION's document: also deduped.
                        "file_id": "file-1b",
                        "filename": "8b4f7d2a-1111-2222-3333-444455556666",
                        "score": 1.5,
                        "text": "amf throttling passage",
                        "attributes": {
                            "source": "core/amf-registration-storm.md",
                            "filename": "core_amf-registration-storm_chunk-0006-1b2c3d4e.md",
                        },
                    },
                ],
            },
            {
                "type": "message",
                "content": [
                    {
                        "type": "output_text",
                        "annotations": [{"type": "file_citation", "file_id": "file-1"}],
                    }
                ],
            },
        ]
    }

    citations = extract_citations(response)

    assert [citation["file_id"] for citation in citations] == ["file-1", "file-2"]
    cited, hedged = citations[0], citations[1]
    # The annotated document is cited; its extra chunk did not add a card.
    assert cited["filename"] == "core/amf-registration-storm.md"
    assert cited["consulted"] is False
    assert cited["anchors"] == []
    # attributes.source wins over the UUID top-level filename.
    assert hedged["filename"] == "ip-transport/mpls-lsp-congestion.md"
    assert hedged["quote"] == "lsp congestion passage"
    assert hedged["score"] == pytest.approx(1 - math.exp(-3.0))
    assert hedged["anchor"] is None
    # No marker stamped it: present it as possibly relevant, not asserted.
    assert hedged["consulted"] is True


def test_extract_citations_anchors_marker_stamped_retrieved_file():
    # A marker-stamped file that never got an annotation keeps the anchor
    # the BFF stamped in the answer text, so inline [n] and cards line up;
    # the model cited it explicitly, so it is not hedged.
    response = {
        "output": [
            {
                "type": "file_search_call",
                "results": [
                    {"file_id": "file-1", "filename": "core/amf.md", "score": 0.9, "text": "a"},
                    {
                        "file_id": "file-2",
                        "filename": "ip-transport/mpls.md",
                        "score": 0.8,
                        "text": "b",
                    },
                ],
            },
            {
                "type": "message",
                "content": [
                    {
                        "type": "output_text",
                        "annotations": [
                            {"type": "file_citation", "file_citation": {"file_id": "file-1"}}
                        ],
                    }
                ],
            },
        ]
    }

    citations = extract_citations(response, marker_ids=["file-1", "file-2"])

    assert [citation["file_id"] for citation in citations] == ["file-1", "file-2"]
    assert [citation["anchor"] for citation in citations] == [1, 2]
    assert [citation["anchors"] for citation in citations] == [[1], [2]]
    assert [citation["consulted"] for citation in citations] == [False, False]


def test_extract_citations_collapses_chunk_markers_into_one_card():
    # Several chunks of one runbook collapse into a single card that
    # carries every [n] anchor stamped for them; the first stamped chunk
    # seeds the evidence quote.
    response = {
        "output": [
            {
                "type": "file_search_call",
                "results": [
                    {
                        "file_id": "file-a1",
                        "filename": "core_amf#chunk-0002-1a2b3c4d.md",
                        "score": 0.9,
                        "text": "first amf passage",
                    },
                    {
                        "file_id": "file-a2",
                        "filename": "core_amf#chunk-0005-5e6f7a8b.md",
                        "score": 0.8,
                        "text": "second amf passage",
                    },
                ],
            },
            {"type": "message", "content": [{"type": "output_text", "annotations": []}]},
        ]
    }

    citations = extract_citations(response, marker_ids=["file-a2", "file-a1"])

    assert len(citations) == 1
    card = citations[0]
    assert card["file_id"] == "file-a2"
    assert card["filename"] == "core_amf.md"
    assert card["quote"] == "second amf passage"
    assert card["anchors"] == [1, 2]
    assert card["anchor"] == 1
    assert card["consulted"] is False


def test_extract_citations_orders_by_marker_ids_when_they_match():
    # Citations whose file_id matches a [n] anchor marker come first, in
    # marker order, so card numbering matches the inline anchors.
    response = {
        "output": [
            {
                "type": "message",
                "content": [
                    {
                        "type": "output_text",
                        "annotations": [
                            {"type": "file_citation", "file_citation": {"file_id": "file-1"}},
                            {"type": "file_citation", "file_citation": {"file_id": "file-2"}},
                            {"type": "file_citation", "file_citation": {"file_id": "file-3"}},
                        ],
                    }
                ],
            }
        ]
    }

    citations = extract_citations(response, marker_ids=["file-3", "file-1"])

    assert [citation["file_id"] for citation in citations] == ["file-3", "file-1", "file-2"]
    assert [citation["anchor"] for citation in citations] == [1, 2, None]
    assert [citation["anchors"] for citation in citations] == [[1], [2], []]


def test_normalize_chunks_strips_chunk_suffix_from_document_name():
    results = [
        {
            "file_id": "file-1",
            "filename": "ran/gnb#chunk-0003-1a2b3c4d.md",
            "score": 0.9,
            "content": [{"type": "text", "text": "chunk text"}],
        },
        {
            "file_id": "file-2",
            "filename": "ip-transport/bgp-flap-recovery.md",
            "score": 0.8,
            "content": [{"type": "text", "text": "plain file"}],
        },
    ]

    chunks = normalize_chunks(results)

    assert [chunk["document_name"] for chunk in chunks] == [
        "ran/gnb.md",
        "ip-transport/bgp-flap-recovery.md",
    ]
    assert chunks[0]["content"] == "chunk text"


def test_normalize_chunks_falls_back_to_file_id_without_filename():
    chunks = normalize_chunks([{"file_id": "file-9", "content": []}])

    assert chunks[0]["document_name"] == "file-9"


def test_session_store_caps_history_and_evicts_oldest():
    store = SessionStore(max_sessions=2, max_messages=3)
    owner = "user-1"
    first = store.create(owner)
    second = store.create(owner)
    third = store.create(owner)
    assert not store.exists(owner, first)
    assert store.exists(owner, second)
    assert store.exists(owner, third)

    for index in range(5):
        store.append(owner, third, {"role": "user", "content": f"m{index}"})
    history = store.history(owner, third)
    assert [m["content"] for m in history] == ["m2", "m3", "m4"]


def test_citation_schema_defaults_score_to_none():
    from noka_bff.schemas.chat import Citation

    citation = Citation(file_id="file-1", filename="bgp.md", quote="quote A")

    assert citation.score is None


def test_citation_schema_carries_relevance_score():
    from noka_bff.schemas.chat import Citation

    citation = Citation(file_id="file-1", quote="quote A", score=0.87)

    assert citation.score == 0.87
    assert Citation.model_validate(citation.model_dump()).score == 0.87


def test_extract_citations_marker_files_keep_their_own_anchor():
    # Regression (APPENG-7268): file-a got anchor [1] in the answer text but
    # has no file_citation annotation; file-b is anchor [2] and annotated.
    # Every [n] binds to its own document's card — file-a gets a card
    # carrying anchor 1, file-b carries anchor 2 — so no anchor shifts onto
    # another document's card (the original misattribution).
    response = {
        "output": [
            {
                "type": "message",
                "content": [
                    {
                        "type": "output_text",
                        "annotations": [
                            {"type": "file_citation", "file_citation": {"file_id": "file-b"}}
                        ],
                    }
                ],
            }
        ]
    }

    citations = extract_citations(response, marker_ids=["file-a", "file-b"])

    assert [citation["file_id"] for citation in citations] == ["file-a", "file-b"]
    assert [citation["anchor"] for citation in citations] == [1, 2]


def test_extract_citations_marks_unmatched_annotations_anchorless():
    # Annotations that never got a marker keep anchor None while matched
    # ones are numbered 1-based in marker order.
    response = {
        "output": [
            {
                "type": "message",
                "content": [
                    {
                        "type": "output_text",
                        "annotations": [
                            {"type": "file_citation", "file_citation": {"file_id": "file-orphan"}},
                            {"type": "file_citation", "file_citation": {"file_id": "file-1"}},
                        ],
                    }
                ],
            }
        ]
    }

    citations = extract_citations(response, marker_ids=["file-1"])

    assert [(citation["file_id"], citation["anchor"]) for citation in citations] == [
        ("file-1", 1),
        ("file-orphan", None),
    ]


def test_safe_citation_preserves_stamped_anchor():
    from noka_bff.services.chat_service import _safe_citation

    kept = _safe_citation(
        {"file_id": "file-b", "filename": "b.md", "quote": "q", "score": 0.5, "anchor": 2}
    )
    assert kept["anchor"] == 2

    # Missing or invalid anchors degrade to None instead of blocking the
    # answer.
    assert _safe_citation({"file_id": "file-b", "quote": "q"})["anchor"] is None
    assert _safe_citation({"file_id": "file-b", "quote": "q", "anchor": "2"})["anchor"] is None
    assert _safe_citation({"file_id": "file-b", "quote": "q", "anchor": 0})["anchor"] is None

    # The hedged may-relate flag survives sanitization.
    assert (
        _safe_citation({"file_id": "file-b", "quote": "q", "consulted": True})["consulted"] is True
    )
    assert _safe_citation({"file_id": "file-b", "quote": "q"})["consulted"] is False

    # Every anchor stamped for the document's chunks survives sanitization;
    # a bare anchor is absorbed into the list.
    assert _safe_citation({"file_id": "file-b", "quote": "q", "anchor": 2, "anchors": [2, 5]})[
        "anchors"
    ] == [2, 5]
    assert _safe_citation({"file_id": "file-b", "quote": "q", "anchor": 3})["anchors"] == [3]
    assert _safe_citation({"file_id": "file-b", "quote": "q"})["anchors"] == []

    # Scores outside 0..1 are invalid relevance and null out. ogx_client
    # normalizes BM25 scores, so this guards against a future producer
    # leaking raw scores through to the badge.
    assert _safe_citation({"file_id": "file-b", "quote": "q", "score": 3.6})["score"] is None
    assert _safe_citation({"file_id": "file-b", "quote": "q", "score": 0.5})["score"] == 0.5


def test_citation_schema_defaults_anchor_to_none():
    from noka_bff.schemas.chat import Citation

    citation = Citation(file_id="file-1", quote="quote A")

    assert citation.anchor is None
