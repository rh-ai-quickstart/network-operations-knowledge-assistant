"""Unit tests for OGX payload parsing and the session store."""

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
        {"file_id": "file-1", "filename": None, "quote": "quote A", "score": None},
        {
            "file_id": "file-2",
            "filename": "bgp-flap-runbook.md",
            "quote": None,
            "score": None,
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
                        "filename": "ran/gnb#chunk-0003-1a2b3c4d.md",
                        "score": 0.87,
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
            "filename": "ran/gnb.md",
            "quote": "cell outage recovery procedure",
            "score": 0.87,
        }
    ]


def test_extract_citations_prefers_annotation_quote_and_filename_over_passage():
    # The annotation's own quote/filename win; the passage fills only gaps.
    response = {
        "output": [
            {
                "type": "file_search_call",
                "results": [
                    {
                        "file_id": "file-1",
                        "filename": "ip-transport/bgp-flap-recovery.md",
                        "score": 0.5,
                        "text": "passage text",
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
                                    "quote": "annotation quote",
                                },
                            }
                        ],
                    }
                ],
            },
        ]
    }

    citations = extract_citations(response)

    assert citations[0]["quote"] == "annotation quote"
    assert citations[0]["filename"] == "ran/gnb.md"
    assert citations[0]["score"] == 0.5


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
