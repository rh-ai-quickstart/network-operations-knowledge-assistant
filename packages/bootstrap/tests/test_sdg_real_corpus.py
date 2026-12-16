"""Real-corpus regression tests for SDG runbook assembly, compact teacher, and citations."""

import json
import re
from pathlib import Path

import pytest
from bootstrap import sdg_compact, sdg_extended
from bootstrap.docling_parse import domain_for, ft_dataset_rows, parse_markdown
from bootstrap.sdg_run import (
    CITATION_MARKER_PATTERN,
    FLOW_NAMES,
    SDG_OUTPUT_S3_KEY,
    SdgError,
    _production_system_prompt,
    _to_tool_conversation_row,
    _training_row,
    run_sdg,
)

from tests.test_sdg_run import (
    BUCKET,
    SEED_ROWS,
    FakeTeacher,
    fake_run_flows,
    make_client,
    make_settings,
)

CORPUS_ROOT = Path(__file__).resolve().parents[3] / "corpus" / "runbooks"


def _real_seed_rows() -> list[dict]:
    rows: list[dict] = []
    for path in sorted(CORPUS_ROOT.rglob("*.md")):
        rel = path.relative_to(CORPUS_ROOT).as_posix()
        document = parse_markdown(rel, path.read_bytes())
        rows.extend(ft_dataset_rows(document, domain=domain_for(rel)))
    return rows


def test_full_runbooks_reconstructs_all_ten_real_runbooks_with_procedures():
    """Regression pin: extended SDG must receive complete runbooks with
    section headings, never 15-word metadata stubs from HierarchicalChunker row [0]."""
    seed_rows = _real_seed_rows()
    runbooks = sdg_extended._full_runbooks(seed_rows)

    assert len(runbooks) == 10
    for runbook in runbooks:
        text = runbook["document"]
        words = len(text.split())
        assert words >= 250, f"{runbook['document_outline']} too short ({words} words)"
        assert "## Procedure" in text or "## Escalation" in text, runbook["document_outline"]


def test_pair_runbooks_prioritizes_cross_referenced_real_runbooks():
    runbooks = sdg_extended._full_runbooks(_real_seed_rows())
    pairs = sdg_extended._pair_runbooks(runbooks, 15)

    assert len(pairs) == 15
    pair_id_sets = [{sdg_extended._runbook_id(a), sdg_extended._runbook_id(b)} for a, b in pairs]
    # RB-ESC-002 explicitly references RB-ESC-001 in its text and References section.
    assert {"RB-ESC-001", "RB-ESC-002"} in pair_id_sets


def test_compact_parse_examples_preserves_document_for_tool_conversation_conversion():
    document = "Escalation triggers: 1000+ affected subscribers or VIP site."
    body = json.dumps(
        {
            kind: {
                "question": f"Question for {kind}?",
                "response": "1000+ affected subscribers or VIP site.",
                "evidence": document,
            }
            for kind in sdg_compact.EXAMPLE_TYPES
        }
    )

    parsed = sdg_compact.parse_examples(body, document)
    system_prompt = _production_system_prompt()
    tool_count = 0
    for flow_name in FLOW_NAMES:
        rows = parsed[flow_name]
        assert len(rows) == 1
        assert rows[0]["document"] == document
        trained = _training_row(rows[0], flow_name, system_prompt)
        if len(trained["messages"]) == 5:
            tool_count += 1
            assert CITATION_MARKER_PATTERN.search(trained["messages"][4]["content"])
    # doc_direct_qa, key_facts, and extractive_summary -> 3 of 4 base flows are tool conversations.
    assert tool_count == 3


def test_tool_conversation_citation_markers_match_flow_semantics():
    system_prompt = _production_system_prompt()
    doc_a = "Target procedure: check show bgp summary."
    doc_b = "Sibling procedure: check OTDR traces."

    multi = _to_tool_conversation_row(
        {
            "document": f"{doc_a}\n\n---\n\n{doc_b}",
            "question": "Both incidents?",
            "response": "Handle A and handle B.",
        },
        system_prompt,
        flow_name="multi_incident",
    )
    tool_markers = CITATION_MARKER_PATTERN.findall(multi["messages"][3]["content"])
    answer_markers = CITATION_MARKER_PATTERN.findall(multi["messages"][4]["content"])
    assert len(tool_markers) == 2
    assert answer_markers == tool_markers

    distractor = _to_tool_conversation_row(
        {
            "document": f"{doc_a}\n\n---\n\n{doc_b}",
            "question": "Target incident only?",
            "response": "Handle A only.",
        },
        system_prompt,
        flow_name="distractor_negative",
    )
    distractor_tool_markers = CITATION_MARKER_PATTERN.findall(distractor["messages"][3]["content"])
    distractor_answer_markers = CITATION_MARKER_PATTERN.findall(
        distractor["messages"][4]["content"]
    )
    assert len(distractor_tool_markers) == 2
    assert distractor_answer_markers == distractor_tool_markers[:1]

    gap = _to_tool_conversation_row(
        {
            "document": doc_a,
            "question": "Unrelated?",
            "response": "The runbooks do not cover this.",
        },
        system_prompt,
        flow_name="not_covered",
    )
    assert not re.search(CITATION_MARKER_PATTERN, gap["messages"][4]["content"])


def test_enabled_extended_class_zero_rows_fails_run_sdg(monkeypatch):
    monkeypatch.delenv("TEACHER_MODEL", raising=False)
    monkeypatch.setenv("SDG_LIST_ENUMERATION_PER_RUNBOOK", "2")
    monkeypatch.setattr(sdg_extended, "generate_list_enumeration", lambda *args: [])
    client = make_client(SEED_ROWS)

    with pytest.raises(SdgError, match="zero rows from:.*list_enumeration"):
        run_sdg(
            settings=make_settings(),
            client=client,
            teacher=FakeTeacher(),
            run_flows=fake_run_flows,
        )
    assert (BUCKET, SDG_OUTPUT_S3_KEY) not in client.objects


def test_extended_batching_splits_counts_and_differentiates_batch_payloads():
    assert sdg_extended._batch_sizes(1) == [1]
    assert sdg_extended._batch_sizes(6) == [3, 3]
    assert sdg_extended._batch_sizes(10) == [3, 3, 3, 1]
    assert sdg_extended._batch_sizes(8) == [3, 3, 2]

    rep = {"document": "Escalation trigger: 1000+ subscribers.", "document_outline": "RB"}
    single = json.loads(sdg_extended._list_enumeration_messages(rep, 2, 0, 1)[1]["content"])
    assert "batch" not in single
    assert single["examples_wanted"] == 2

    b1 = json.loads(sdg_extended._list_enumeration_messages(rep, 3, 0, 3)[1]["content"])
    b2 = json.loads(sdg_extended._list_enumeration_messages(rep, 3, 1, 3)[1]["content"])
    assert b1["batch"]["index"] == 1 and b1["batch"]["total"] == 3
    assert b2["batch"]["index"] == 2 and b2["batch"]["total"] == 3
    assert b1 != b2
