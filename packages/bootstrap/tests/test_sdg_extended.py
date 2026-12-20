"""Extended SDG example classes: multi-incident, not-covered,
distractor-negative, contrastive-pair, list-enumeration.

The teacher is doubled (a canned litellm completion, the same trick
test_sdg_compact uses); S3 is the FakeS3Client. The run_sdg integration
tests at the bottom exercise the mixing step: the extended classes'
rows must become serving-shaped tool conversations the trainer accepts.
"""

import json
from types import SimpleNamespace

import pytest

pytest.importorskip("sdg_hub")

from bootstrap import sdg_extended
from bootstrap.sdg_extended import (
    CONTRASTIVE_PER_RUNBOOK_ENV,
    DEFAULT_CONTRASTIVE_PER_RUNBOOK,
    DEFAULT_DISTRACTOR_PER_RUNBOOK,
    DEFAULT_LIST_ENUMERATION_PER_RUNBOOK,
    DEFAULT_MULTI_INCIDENT_PAIRS,
    DEFAULT_MULTI_INCIDENT_PER_PAIR,
    DEFAULT_NOT_COVERED_PER_RUNBOOK,
    DISTRACTOR_PER_RUNBOOK_ENV,
    LIST_ENUMERATION_PER_RUNBOOK_ENV,
    MULTI_INCIDENT_PAIRS_ENV,
    MULTI_INCIDENT_PER_PAIR_ENV,
    NOT_COVERED_PER_RUNBOOK_ENV,
    generate_contrastive_pairs,
    generate_distractor_negatives,
    generate_list_enumeration,
    generate_multi_incident,
    generate_not_covered,
    parse_contrastive,
    parse_distractor_negative,
    parse_list_enumeration,
    parse_multi_incident,
    parse_not_covered,
)
from bootstrap.sdg_run import EXTENDED_CLASSES, SDG_OUTPUT_S3_KEY, SdgError, run_sdg

from tests.test_sdg_run import (
    BUCKET,
    SEED_ROWS,
    FakeTeacher,
    fake_run_flows,
    make_client,
    make_settings,
)

DOC_A = "Dispatch after 30 minutes of sustained alarm activity."
DOC_B = "Escalate to vendor TAC within 15 minutes of a confirmed BTS failure."
RUNBOOK_A = {"document": DOC_A, "document_outline": "runbook a", "domain": "triage"}
RUNBOOK_B = {"document": DOC_B, "document_outline": "runbook b", "domain": "escalation"}


def multi_incident_response(question: str = "How do I handle both incidents at once?") -> str:
    return json.dumps(
        {
            "examples": [
                {
                    "question": question,
                    "response": (
                        "## Incident A\nPer runbook a: dispatch after 30 minutes.\n\n"
                        "## Incident B\nPer runbook b: escalate to vendor TAC within 15 minutes."
                    ),
                    "evidence_a": DOC_A,
                    "evidence_b": DOC_B,
                }
            ]
        }
    )


def not_covered_response(question: str, response: str) -> str:
    return json.dumps({"examples": [{"question": question, "response": response}]})


def strict_scope_response(question: str, response: str, evidence: str) -> str:
    return json.dumps(
        {"examples": [{"question": question, "response": response, "evidence": evidence}]}
    )


def teacher_double(responses: list[str]):
    """A litellm completion double handing out canned bodies in order."""
    sent = []

    def complete(**kwargs):
        sent.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=responses.pop(0)))],
            usage=SimpleNamespace(total_tokens=100),
        )

    complete.sent = sent
    return complete


def seed_with_two_runbooks() -> list[dict]:
    return [RUNBOOK_A, RUNBOOK_B]


# ─── multi-incident ──────────────────────────────────────────────────────


def test_multi_incident_generates_examples_grounded_in_both_runbooks(monkeypatch):
    monkeypatch.setenv(MULTI_INCIDENT_PAIRS_ENV, "2")
    completion = teacher_double([multi_incident_response()])
    monkeypatch.setattr(sdg_extended, "completion", completion)
    client = make_client()

    rows = generate_multi_incident(client, BUCKET, seed_with_two_runbooks(), FakeTeacher())

    # 2 requested pairs from 2 runbooks dedupe to 1 unordered pair -> 1 call.
    assert len(rows) == 1
    assert rows[0]["question"] == "How do I handle both incidents at once?"
    assert DOC_A in rows[0]["document"] and DOC_B in rows[0]["document"]
    assert "## Incident A" in rows[0]["response"]
    assert len(completion.sent) == 1
    # The teacher saw both excerpts and the examples_wanted count.
    user_content = json.loads(completion.sent[0]["messages"][1]["content"])
    assert user_content["runbook_a"]["excerpt"] == DOC_A
    assert user_content["runbook_b"]["excerpt"] == DOC_B
    assert user_content["examples_wanted"] == 1
    # Checkpointed: a second run makes no teacher call and returns the same rows.
    assert generate_multi_incident(client, BUCKET, seed_with_two_runbooks(), FakeTeacher()) == rows
    assert len(completion.sent) == 1


def test_multi_incident_drops_examples_whose_evidence_is_not_verbatim(monkeypatch):
    monkeypatch.setenv(MULTI_INCIDENT_PAIRS_ENV, "1")
    tampered = json.loads(multi_incident_response())
    tampered["examples"][0]["evidence_b"] = "Escalate to the vendor TAC within 60 minutes."
    monkeypatch.setattr(sdg_extended, "completion", teacher_double([json.dumps(tampered)]))

    rows = generate_multi_incident(make_client(), BUCKET, seed_with_two_runbooks(), FakeTeacher())

    assert rows == []


def test_multi_incident_disabled_returns_none_without_touching_the_teacher(monkeypatch):
    monkeypatch.setenv(MULTI_INCIDENT_PAIRS_ENV, "0")
    monkeypatch.setattr(sdg_extended, "completion", lambda **kwargs: pytest.fail("teacher called"))
    assert generate_multi_incident(None, BUCKET, seed_with_two_runbooks(), FakeTeacher()) is None


def test_multi_incident_requires_two_runbooks(monkeypatch):
    monkeypatch.setenv(MULTI_INCIDENT_PAIRS_ENV, "1")
    with pytest.raises(SdgError, match="at least two runbooks"):
        generate_multi_incident(None, BUCKET, [RUNBOOK_A], FakeTeacher())


def test_multi_incident_treats_sections_of_one_runbook_as_one_runbook(monkeypatch):
    """Real parser shape: ``document_outline`` is a per-chunk heading path,
    so one runbook spans many section outlines. A single-runbook corpus
    must still fail the two-runbook guard — sections are not runbooks."""
    monkeypatch.setenv(MULTI_INCIDENT_PAIRS_ENV, "1")
    sections_of_one_runbook = [
        {
            "document": f"doc {section}",
            "document_outline": f"Runbook: AMF Storm > {section}",
            "domain": "amf",
        }
        for section in ("Triggers", "Diagnosis", "Resolution")
    ]
    with pytest.raises(SdgError, match="at least two runbooks"):
        generate_multi_incident(None, BUCKET, sections_of_one_runbook, FakeTeacher())


def test_multi_incident_honors_the_configured_pair_count_on_a_small_corpus(monkeypatch):
    """4 runbooks hold 6 distinct pairs; a fixed rotation offset (n // 2)
    revisits each pair after n/2 steps, so it used to deliver only 2 of
    the 4 configured pairs."""
    monkeypatch.setenv(MULTI_INCIDENT_PAIRS_ENV, "4")
    seeds = [
        {"document": "doc a", "document_outline": "runbook a", "domain": "triage"},
        {"document": "doc b", "document_outline": "runbook b", "domain": "escalation"},
        {"document": "doc c", "document_outline": "runbook c", "domain": "ran"},
        {"document": "doc d", "document_outline": "runbook d", "domain": "core"},
    ]

    sent: list[dict] = []

    def respond_to_pair(**kwargs):
        sent.append(kwargs)
        content = json.loads(kwargs["messages"][1]["content"])
        excerpt_a = content["runbook_a"]["excerpt"]
        excerpt_b = content["runbook_b"]["excerpt"]
        body = json.dumps(
            {
                "examples": [
                    {
                        "question": f"Handle {excerpt_a} with {excerpt_b}?",
                        "response": "## Incident A\n...\n\n## Incident B\n...",
                        "evidence_a": excerpt_a,
                        "evidence_b": excerpt_b,
                    }
                ]
            }
        )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=body))],
            usage=SimpleNamespace(total_tokens=100),
        )

    monkeypatch.setattr(sdg_extended, "completion", respond_to_pair)

    rows = generate_multi_incident(make_client(), BUCKET, seeds, FakeTeacher())

    assert len(rows) == 4
    assert len(sent) == 4
    excerpt_pairs = {
        frozenset(
            (
                json.loads(call["messages"][1]["content"])["runbook_a"]["excerpt"],
                json.loads(call["messages"][1]["content"])["runbook_b"]["excerpt"],
            )
        )
        for call in sent
    }
    assert len(excerpt_pairs) == 4
    assert all(len(pair) == 2 for pair in excerpt_pairs)


@pytest.mark.parametrize("env_value", ["not-a-number", "-1"])
def test_multi_incident_validates_its_config(monkeypatch, env_value):
    monkeypatch.setenv(MULTI_INCIDENT_PAIRS_ENV, env_value)
    with pytest.raises(SdgError, match=MULTI_INCIDENT_PAIRS_ENV):
        generate_multi_incident(None, BUCKET, seed_with_two_runbooks(), FakeTeacher())


def test_multi_incident_per_pair_must_be_positive(monkeypatch):
    monkeypatch.setenv(MULTI_INCIDENT_PAIRS_ENV, "1")
    monkeypatch.setenv("SDG_MULTI_INCIDENT_PER_PAIR", "0")
    with pytest.raises(SdgError, match="SDG_MULTI_INCIDENT_PER_PAIR"):
        generate_multi_incident(None, BUCKET, seed_with_two_runbooks(), FakeTeacher())


def test_multi_incident_dedupes_questions_across_pairs(monkeypatch):
    # 4 runbooks, 2 requested pairs (rotation: a+c, b+d) -> the same
    # question grounded in each pair's own sources: kept once.
    monkeypatch.setenv(MULTI_INCIDENT_PAIRS_ENV, "2")
    seeds = [
        RUNBOOK_A,
        RUNBOOK_B,
        {"document": "doc c", "document_outline": "runbook c", "domain": "ran"},
        {"document": "doc d", "document_outline": "runbook d", "domain": "core"},
    ]

    def response(evidence_a: str, evidence_b: str) -> str:
        return json.dumps(
            {
                "examples": [
                    {
                        "question": "How do I handle both incidents at once?",
                        "response": "## Incident A\n...\n\n## Incident B\n...",
                        "evidence_a": evidence_a,
                        "evidence_b": evidence_b,
                    }
                ]
            }
        )

    monkeypatch.setattr(
        sdg_extended,
        "completion",
        teacher_double([response(DOC_A, "doc c"), response(DOC_B, "doc d")]),
    )

    rows = generate_multi_incident(make_client(), BUCKET, seeds, FakeTeacher())

    assert len(rows) == 1


# ─── not-covered ─────────────────────────────────────────────────────────


def test_not_covered_treats_sections_of_one_runbook_as_one_runbook(monkeypatch):
    """Real parser shape: ``document_outline`` is a per-chunk heading path,
    so one runbook spans many section outlines. One teacher call per
    runbook (not per section), with runbook titles in corpus_runbooks."""
    monkeypatch.setenv(NOT_COVERED_PER_RUNBOOK_ENV, "1")
    completion = teacher_double(
        [
            not_covered_response(
                "How do I rebalance the AMF pool?",
                "The runbooks do not cover AMF pool rebalancing.",
            )
        ]
    )
    monkeypatch.setattr(sdg_extended, "completion", completion)
    seeds = [
        {
            "document": f"amf storm section: {section}",
            "document_outline": f"Runbook: AMF Registration Storm > {section}",
            "domain": "amf",
        }
        for section in ("Triggers", "Diagnosis", "Resolution")
    ]

    rows = generate_not_covered(make_client(), BUCKET, seeds, FakeTeacher())

    assert len(rows) == 1
    assert len(completion.sent) == 1
    user_content = json.loads(completion.sent[0]["messages"][1]["content"])
    assert user_content["corpus_runbooks"] == ["Runbook: AMF Registration Storm"]
    assert user_content["excerpt"] == (
        "# Runbook: AMF Registration Storm\n\n"
        "## Triggers\n"
        "amf storm section: Triggers\n\n"
        "## Diagnosis\n"
        "amf storm section: Diagnosis\n\n"
        "## Resolution\n"
        "amf storm section: Resolution"
    )


def test_not_covered_generates_plain_refusals_with_the_source_as_context(monkeypatch):
    monkeypatch.setenv(NOT_COVERED_PER_RUNBOOK_ENV, "1")
    completion = teacher_double(
        [
            not_covered_response(
                "How do I perform a hub-site recovery?",
                "The runbooks do not cover hub-site recovery.",
            ),
            not_covered_response(
                "How do I drain an LSP before maintenance?",
                "The runbooks do not cover LSP draining.",
            ),
        ]
    )
    monkeypatch.setattr(sdg_extended, "completion", completion)
    client = make_client()

    rows = generate_not_covered(client, BUCKET, seed_with_two_runbooks(), FakeTeacher())

    assert len(rows) == 2  # one per runbook, each capped at 1 example
    assert {row["question"] for row in rows} == {
        "How do I perform a hub-site recovery?",
        "How do I drain an LSP before maintenance?",
    }
    assert all("do not cover" in row["response"] for row in rows)
    assert all(row["document"] in (DOC_A, DOC_B) for row in rows)
    # Every runbook's title is in every prompt, so the teacher can avoid
    # procedures another runbook covers.
    for call in completion.sent:
        user_content = json.loads(call["messages"][1]["content"])
        assert user_content["corpus_runbooks"] == ["runbook a", "runbook b"]
        assert user_content["examples_wanted"] == 1


def test_not_covered_capped_at_the_configured_per_runbook_count(monkeypatch):
    monkeypatch.setenv(NOT_COVERED_PER_RUNBOOK_ENV, "1")
    body = json.dumps(
        {
            "examples": [
                {"question": "q1", "response": "The runbooks do not cover this."},
                {"question": "q2", "response": "The runbooks do not cover this either."},
            ]
        }
    )
    monkeypatch.setattr(sdg_extended, "completion", teacher_double([body]))

    rows = generate_not_covered(make_client(), BUCKET, [RUNBOOK_A], FakeTeacher())

    assert len(rows) == 1
    assert rows[0]["question"] == "q1"


def test_not_covered_disabled_returns_none_without_touching_the_teacher(monkeypatch):
    monkeypatch.setenv(NOT_COVERED_PER_RUNBOOK_ENV, "0")
    monkeypatch.setattr(sdg_extended, "completion", lambda **kwargs: pytest.fail("teacher called"))
    assert generate_not_covered(None, BUCKET, seed_with_two_runbooks(), FakeTeacher()) is None


def test_not_covered_validates_its_config(monkeypatch):
    monkeypatch.setenv(NOT_COVERED_PER_RUNBOOK_ENV, "-2")
    with pytest.raises(SdgError, match=NOT_COVERED_PER_RUNBOOK_ENV):
        generate_not_covered(None, BUCKET, seed_with_two_runbooks(), FakeTeacher())


def test_extended_class_counts_default_to_the_documented_values(monkeypatch):
    for name in (
        MULTI_INCIDENT_PAIRS_ENV,
        MULTI_INCIDENT_PER_PAIR_ENV,
        NOT_COVERED_PER_RUNBOOK_ENV,
        DISTRACTOR_PER_RUNBOOK_ENV,
        CONTRASTIVE_PER_RUNBOOK_ENV,
        LIST_ENUMERATION_PER_RUNBOOK_ENV,
    ):
        monkeypatch.delenv(name, raising=False)
    assert sdg_extended._class_count(MULTI_INCIDENT_PAIRS_ENV, DEFAULT_MULTI_INCIDENT_PAIRS) == 45
    assert (
        sdg_extended._class_count(MULTI_INCIDENT_PER_PAIR_ENV, DEFAULT_MULTI_INCIDENT_PER_PAIR) == 9
    )
    assert (
        sdg_extended._class_count(NOT_COVERED_PER_RUNBOOK_ENV, DEFAULT_NOT_COVERED_PER_RUNBOOK)
        == 40
    )
    assert (
        sdg_extended._class_count(DISTRACTOR_PER_RUNBOOK_ENV, DEFAULT_DISTRACTOR_PER_RUNBOOK) == 36
    )
    assert (
        sdg_extended._class_count(CONTRASTIVE_PER_RUNBOOK_ENV, DEFAULT_CONTRASTIVE_PER_RUNBOOK)
        == 36
    )
    assert (
        sdg_extended._class_count(
            LIST_ENUMERATION_PER_RUNBOOK_ENV, DEFAULT_LIST_ENUMERATION_PER_RUNBOOK
        )
        == 28
    )


# ─── distractor negatives ────────────────────────────────────────────────


def test_distractor_negative_generates_examples_grounded_in_the_target(monkeypatch):
    monkeypatch.setenv(DISTRACTOR_PER_RUNBOOK_ENV, "1")
    completion = teacher_double(
        [
            strict_scope_response(
                "When do I dispatch a technician?", "Dispatch after 30 minutes.", DOC_A
            ),
            '{"examples": []}',
        ]
    )
    monkeypatch.setattr(sdg_extended, "completion", completion)
    client = make_client()

    rows = generate_distractor_negatives(client, BUCKET, seed_with_two_runbooks(), FakeTeacher())

    assert len(rows) == 1  # runbook b's teacher call legitimately produced nothing
    assert rows[0]["question"] == "When do I dispatch a technician?"
    # The sibling rides along in the context, after the target.
    assert rows[0]["document"] == f"{DOC_A}\n\n---\n\n{DOC_B}"
    assert len(completion.sent) == 2
    # The teacher saw both excerpts and the examples_wanted count.
    user_content = json.loads(completion.sent[0]["messages"][1]["content"])
    assert user_content["runbook"]["excerpt"] == DOC_A
    assert user_content["sibling_runbook"]["excerpt"] == DOC_B
    assert user_content["examples_wanted"] == 1
    # Checkpointed: a second run makes no teacher call and returns the same rows.
    assert (
        generate_distractor_negatives(client, BUCKET, seed_with_two_runbooks(), FakeTeacher())
        == rows
    )
    assert len(completion.sent) == 2


def test_distractor_negative_drops_examples_whose_evidence_is_not_verbatim(monkeypatch):
    monkeypatch.setenv(DISTRACTOR_PER_RUNBOOK_ENV, "1")
    tampered = strict_scope_response(
        "When do I dispatch a technician?",
        "Dispatch after 30 minutes.",
        "Escalate to the vendor TAC within 60 minutes.",
    )
    monkeypatch.setattr(sdg_extended, "completion", teacher_double([tampered, tampered]))

    rows = generate_distractor_negatives(
        make_client(), BUCKET, seed_with_two_runbooks(), FakeTeacher()
    )

    assert rows == []


def test_distractor_negative_drops_responses_quoting_sibling_lines(monkeypatch):
    """The class exists to block cross-runbook blending, so an answer that
    copies a sibling-only line verbatim must not reach the training set."""
    monkeypatch.setenv(DISTRACTOR_PER_RUNBOOK_ENV, "1")
    blended = strict_scope_response(
        "When do I dispatch a technician?",
        f"Dispatch after 30 minutes.\n{DOC_B}",
        DOC_A,
    )
    monkeypatch.setattr(sdg_extended, "completion", teacher_double([blended, blended]))

    rows = generate_distractor_negatives(
        make_client(), BUCKET, seed_with_two_runbooks(), FakeTeacher()
    )

    assert rows == []


def test_distractor_negative_allows_sibling_lines_the_target_also_states(monkeypatch):
    """Runbooks share domain boilerplate; quoting a line both runbooks
    carry is grounding, not blending."""
    monkeypatch.setenv(DISTRACTOR_PER_RUNBOOK_ENV, "1")
    shared = "Check interface error counters on the affected link."
    target = f"{shared}\nDispatch after 30 minutes."
    sibling = f"{shared}\nReset the transceiver optics."
    seeds = [
        {"document": target, "document_outline": "runbook a", "domain": "ip-transport"},
        {"document": sibling, "document_outline": "runbook b", "domain": "ip-transport"},
    ]
    kept = strict_scope_response(
        "How do I start diagnosing the flapping link?",
        f"{shared}\nDispatch after 30 minutes.",
        target,
    )
    monkeypatch.setattr(sdg_extended, "completion", teacher_double([kept, '{"examples": []}']))

    rows = generate_distractor_negatives(make_client(), BUCKET, seeds, FakeTeacher())

    assert len(rows) == 1
    assert shared in rows[0]["response"]


def test_distractor_negative_prefers_a_same_domain_sibling(monkeypatch):
    monkeypatch.setenv(DISTRACTOR_PER_RUNBOOK_ENV, "1")
    sent: list[dict] = []

    def respond(**kwargs):
        sent.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"examples": []}'))],
            usage=SimpleNamespace(total_tokens=100),
        )

    monkeypatch.setattr(sdg_extended, "completion", respond)
    seeds = [
        {"document": "doc a", "document_outline": "runbook a", "domain": "ip-transport"},
        {"document": "doc b", "document_outline": "runbook b", "domain": "ip-transport"},
        {"document": "doc c", "document_outline": "runbook c", "domain": "escalation"},
    ]

    generate_distractor_negatives(make_client(), BUCKET, seeds, FakeTeacher())

    siblings = {
        json.loads(call["messages"][1]["content"])["runbook"]["excerpt"]: json.loads(
            call["messages"][1]["content"]
        )["sibling_runbook"]["excerpt"]
        for call in sent
    }
    # Same-domain siblings pair up; the odd one out falls back to the
    # first other runbook.
    assert siblings == {"doc a": "doc b", "doc b": "doc a", "doc c": "doc a"}


def test_distractor_negative_capped_at_the_configured_per_runbook_count(monkeypatch):
    monkeypatch.setenv(DISTRACTOR_PER_RUNBOOK_ENV, "1")

    def two_examples(question: str, evidence: str) -> str:
        return json.dumps(
            {
                "examples": [
                    {
                        "question": f"{question} first",
                        "response": "Grounded answer.",
                        "evidence": evidence,
                    },
                    {
                        "question": f"{question} second",
                        "response": "Another grounded answer.",
                        "evidence": evidence,
                    },
                ]
            }
        )

    # Each runbook's teacher call offers two examples; the per-runbook cap
    # keeps one per runbook.
    monkeypatch.setattr(
        sdg_extended,
        "completion",
        teacher_double([two_examples("a", DOC_A), two_examples("b", DOC_B)]),
    )

    rows = generate_distractor_negatives(
        make_client(), BUCKET, seed_with_two_runbooks(), FakeTeacher()
    )

    assert len(rows) == 2  # one per runbook, each capped at 1 example
    assert {row["question"] for row in rows} == {"a first", "b first"}


def test_distractor_negative_disabled_returns_none_without_touching_the_teacher(monkeypatch):
    monkeypatch.setenv(DISTRACTOR_PER_RUNBOOK_ENV, "0")
    monkeypatch.setattr(sdg_extended, "completion", lambda **kwargs: pytest.fail("teacher called"))
    assert (
        generate_distractor_negatives(None, BUCKET, seed_with_two_runbooks(), FakeTeacher()) is None
    )


def test_distractor_negative_requires_two_runbooks(monkeypatch):
    monkeypatch.setenv(DISTRACTOR_PER_RUNBOOK_ENV, "1")
    with pytest.raises(SdgError, match="at least two runbooks"):
        generate_distractor_negatives(None, BUCKET, [RUNBOOK_A], FakeTeacher())


@pytest.mark.parametrize("env_value", ["not-a-number", "-1"])
def test_distractor_negative_validates_its_config(monkeypatch, env_value):
    monkeypatch.setenv(DISTRACTOR_PER_RUNBOOK_ENV, env_value)
    with pytest.raises(SdgError, match=DISTRACTOR_PER_RUNBOOK_ENV):
        generate_distractor_negatives(None, BUCKET, seed_with_two_runbooks(), FakeTeacher())


# ─── contrastive pairs ───────────────────────────────────────────────────


def test_contrastive_generates_examples_grounded_in_the_runbook(monkeypatch):
    monkeypatch.setenv(CONTRASTIVE_PER_RUNBOOK_ENV, "1")
    completion = teacher_double(
        [
            strict_scope_response(
                "When does sustained alarm activity require a dispatch?",
                "Dispatch after 30 minutes of sustained alarm activity.",
                DOC_A,
            ),
            strict_scope_response(
                "When does a BTS failure open a Severity-1 case?",
                "Escalate to vendor TAC within 15 minutes of a confirmed BTS failure.",
                DOC_B,
            ),
        ]
    )
    monkeypatch.setattr(sdg_extended, "completion", completion)
    client = make_client()

    rows = generate_contrastive_pairs(client, BUCKET, seed_with_two_runbooks(), FakeTeacher())

    assert len(rows) == 2  # one per runbook
    assert {row["document"] for row in rows} == {DOC_A, DOC_B}
    assert len(completion.sent) == 2
    user_content = json.loads(completion.sent[0]["messages"][1]["content"])
    assert user_content["runbook"]["excerpt"] == DOC_A
    assert "sibling_runbook" not in user_content
    # Checkpointed: a second run makes no teacher call and returns the same rows.
    assert (
        generate_contrastive_pairs(client, BUCKET, seed_with_two_runbooks(), FakeTeacher()) == rows
    )
    assert len(completion.sent) == 2


def test_contrastive_drops_examples_whose_evidence_is_not_verbatim(monkeypatch):
    monkeypatch.setenv(CONTRASTIVE_PER_RUNBOOK_ENV, "1")
    tampered = strict_scope_response("q", "Dispatch after 30 minutes.", "Not in the runbook.")
    monkeypatch.setattr(sdg_extended, "completion", teacher_double([tampered, tampered]))

    rows = generate_contrastive_pairs(
        make_client(), BUCKET, seed_with_two_runbooks(), FakeTeacher()
    )

    assert rows == []


def test_contrastive_disabled_returns_none_without_touching_the_teacher(monkeypatch):
    monkeypatch.setenv(CONTRASTIVE_PER_RUNBOOK_ENV, "0")
    monkeypatch.setattr(sdg_extended, "completion", lambda **kwargs: pytest.fail("teacher called"))
    assert generate_contrastive_pairs(None, BUCKET, seed_with_two_runbooks(), FakeTeacher()) is None


@pytest.mark.parametrize("env_value", ["not-a-number", "-1"])
def test_contrastive_validates_its_config(monkeypatch, env_value):
    monkeypatch.setenv(CONTRASTIVE_PER_RUNBOOK_ENV, env_value)
    with pytest.raises(SdgError, match=CONTRASTIVE_PER_RUNBOOK_ENV):
        generate_contrastive_pairs(None, BUCKET, seed_with_two_runbooks(), FakeTeacher())


# ─── list enumeration ───────────────────────────────────────────────────


def test_list_enumeration_generates_examples_grounded_in_the_runbook(monkeypatch):
    monkeypatch.setenv(LIST_ENUMERATION_PER_RUNBOOK_ENV, "1")
    completion = teacher_double(
        [
            strict_scope_response(
                "List all dispatch conditions in runbook a.",
                "- Dispatch after 30 minutes of sustained alarm activity.",
                DOC_A,
            ),
            strict_scope_response(
                "List all TAC escalation triggers in runbook b.",
                "- Escalate to vendor TAC within 15 minutes of a confirmed BTS failure.",
                DOC_B,
            ),
        ]
    )
    monkeypatch.setattr(sdg_extended, "completion", completion)
    client = make_client()

    rows = generate_list_enumeration(client, BUCKET, seed_with_two_runbooks(), FakeTeacher())

    assert len(rows) == 2
    assert {row["document"] for row in rows} == {DOC_A, DOC_B}
    assert len(completion.sent) == 2
    user_content = json.loads(completion.sent[0]["messages"][1]["content"])
    assert user_content["runbook"]["excerpt"] == DOC_A
    assert user_content["examples_wanted"] == 1
    assert "batch" not in user_content
    # Checkpointed: a second run makes no teacher call and returns the same rows.
    assert (
        generate_list_enumeration(client, BUCKET, seed_with_two_runbooks(), FakeTeacher()) == rows
    )
    assert len(completion.sent) == 2


def test_list_enumeration_drops_examples_whose_evidence_is_not_verbatim(monkeypatch):
    monkeypatch.setenv(LIST_ENUMERATION_PER_RUNBOOK_ENV, "1")
    tampered = strict_scope_response("q", "- Item 1", "Not in the runbook.")
    monkeypatch.setattr(sdg_extended, "completion", teacher_double([tampered, tampered]))

    rows = generate_list_enumeration(make_client(), BUCKET, seed_with_two_runbooks(), FakeTeacher())

    assert rows == []


def test_list_enumeration_disabled_returns_none_without_touching_the_teacher(monkeypatch):
    monkeypatch.setenv(LIST_ENUMERATION_PER_RUNBOOK_ENV, "0")
    monkeypatch.setattr(sdg_extended, "completion", lambda **kwargs: pytest.fail("teacher called"))
    assert generate_list_enumeration(None, BUCKET, seed_with_two_runbooks(), FakeTeacher()) is None


@pytest.mark.parametrize("env_value", ["not-a-number", "-1"])
def test_list_enumeration_validates_its_config(monkeypatch, env_value):
    monkeypatch.setenv(LIST_ENUMERATION_PER_RUNBOOK_ENV, env_value)
    with pytest.raises(SdgError, match=LIST_ENUMERATION_PER_RUNBOOK_ENV):
        generate_list_enumeration(None, BUCKET, seed_with_two_runbooks(), FakeTeacher())


def test_extended_generation_batches_large_counts_into_distinct_checkpointed_calls(monkeypatch):
    """Large per-runbook counts split into bounded sub-batches (<= MAX_EXAMPLES_PER_CALL)
    with distinct checkpoint keys so no single completion truncates mid-JSON."""
    monkeypatch.setenv(LIST_ENUMERATION_PER_RUNBOOK_ENV, "7")

    def batch_body(prefix: str, count: int) -> str:
        return json.dumps(
            {
                "examples": [
                    {
                        "question": f"{prefix}-q{i}",
                        "response": f"- Dispatch after 30 minutes ({prefix}-{i}).",
                        "evidence": DOC_A,
                    }
                    for i in range(count)
                ]
            }
        )

    # 7 requested examples -> sub-batches [3, 3, 1]; offer an extra example on
    # the final batch to verify each call enforces its own batch_size cap.
    completion = teacher_double([batch_body("b1", 3), batch_body("b2", 3), batch_body("b3", 2)])
    monkeypatch.setattr(sdg_extended, "completion", completion)
    client = make_client()

    rows = generate_list_enumeration(client, BUCKET, [RUNBOOK_A], FakeTeacher())

    assert len(completion.sent) == 3
    sent_payloads = [json.loads(call["messages"][1]["content"]) for call in completion.sent]
    assert [payload["examples_wanted"] for payload in sent_payloads] == [3, 3, 1]
    assert [payload["batch"]["index"] for payload in sent_payloads] == [1, 2, 3]
    assert all(payload["batch"]["total"] == 3 for payload in sent_payloads)
    assert len(rows) == 7
    assert [row["question"] for row in rows] == [
        "b1-q0",
        "b1-q1",
        "b1-q2",
        "b2-q0",
        "b2-q1",
        "b2-q2",
        "b3-q0",
    ]
    # Re-running reuses all 3 distinct checkpoints with zero new teacher calls.
    assert generate_list_enumeration(client, BUCKET, [RUNBOOK_A], FakeTeacher()) == rows
    assert len(completion.sent) == 3


# ─── parsers ─────────────────────────────────────────────────────────────


def test_parse_multi_incident_skips_incomplete_examples():
    body = json.dumps(
        {"examples": [{"question": "q", "response": "a", "evidence_a": DOC_A, "evidence_b": ""}]}
    )
    assert parse_multi_incident(body, DOC_A, DOC_B) == []


def test_parse_multi_incident_rejects_a_non_object_envelope():
    with pytest.raises(SdgError, match="invalid JSON"):
        parse_multi_incident("{", DOC_A, DOC_B)
    with pytest.raises(SdgError, match="not a JSON object"):
        parse_multi_incident("[]", DOC_A, DOC_B)


def test_parse_not_covered_accepts_an_empty_examples_list():
    assert parse_not_covered('{"examples": []}', DOC_A) == []


def test_parse_distractor_negative_skips_incomplete_examples():
    body = json.dumps({"examples": [{"question": "q", "response": "a", "evidence": ""}]})
    assert parse_distractor_negative(body, DOC_A, DOC_B) == []


def test_parse_distractor_negative_rejects_a_non_object_envelope():
    with pytest.raises(SdgError, match="invalid JSON"):
        parse_distractor_negative("{", DOC_A, DOC_B)
    with pytest.raises(SdgError, match="not a JSON object"):
        parse_distractor_negative("[]", DOC_A, DOC_B)


def test_parse_contrastive_accepts_an_empty_examples_list():
    assert parse_contrastive('{"examples": []}', DOC_A) == []


def test_parse_list_enumeration_accepts_empty_and_skips_incomplete_examples():
    assert parse_list_enumeration('{"examples": []}', DOC_A) == []
    body = json.dumps({"examples": [{"question": "q", "response": "a", "evidence": ""}]})
    assert parse_list_enumeration(body, DOC_A) == []


# ─── run_sdg integration ─────────────────────────────────────────────────


def multi_incident_row() -> dict:
    return {
        "document": f"{DOC_A}\n\n---\n\n{DOC_B}",
        "question": "How do I handle both incidents at once?",
        "response": (
            "## Incident A\nDispatch after 30 minutes.\n\n"
            "## Incident B\nEscalate to vendor TAC within 15 minutes."
        ),
    }


def not_covered_row() -> dict:
    return {
        "document": DOC_A,
        "question": "How do I perform a hub-site recovery?",
        "response": "The runbooks do not cover hub-site recovery.",
    }


def distractor_negative_row() -> dict:
    return {
        "document": f"{DOC_A}\n\n---\n\n{DOC_B}",
        "question": "When do I dispatch a technician?",
        "response": "Dispatch after 30 minutes of sustained alarm activity.",
    }


def contrastive_pair_row() -> dict:
    return {
        "document": DOC_B,
        "question": "When does a BTS failure open a Severity-1 case?",
        "response": "Escalate to vendor TAC within 15 minutes of a confirmed BTS failure.",
    }


def list_enumeration_row() -> dict:
    return {
        "document": DOC_A,
        "question": "List all dispatch conditions for sustained alarm activity.",
        "response": "- Dispatch after 30 minutes of sustained alarm activity.",
    }


def _extended_flows(seed_rows: list[dict], teacher) -> dict[str, list[dict]]:
    assert teacher.models.probes >= 1
    return {"flow-a.yaml": [{"question": "single-turn question", "response": "answer"}]}


def test_run_sdg_mixes_extended_classes_in_as_tool_conversations(monkeypatch):
    """Enabled classes join the flow output and convert to the serving
    shape (system prompt + file_search call + wrapped documents + the
    generated answer) — the exact rows the trainer's
    ToolConversationSample validates."""
    monkeypatch.delenv("TEACHER_MODEL", raising=False)
    monkeypatch.setenv(MULTI_INCIDENT_PAIRS_ENV, "1")
    monkeypatch.setenv(NOT_COVERED_PER_RUNBOOK_ENV, "1")
    monkeypatch.setenv(DISTRACTOR_PER_RUNBOOK_ENV, "1")
    monkeypatch.setenv(CONTRASTIVE_PER_RUNBOOK_ENV, "1")
    monkeypatch.setenv(LIST_ENUMERATION_PER_RUNBOOK_ENV, "1")
    monkeypatch.setattr(
        sdg_extended, "generate_multi_incident", lambda *args: [multi_incident_row()]
    )
    monkeypatch.setattr(sdg_extended, "generate_not_covered", lambda *args: [not_covered_row()])
    monkeypatch.setattr(
        sdg_extended, "generate_distractor_negatives", lambda *args: [distractor_negative_row()]
    )
    monkeypatch.setattr(
        sdg_extended, "generate_contrastive_pairs", lambda *args: [contrastive_pair_row()]
    )
    monkeypatch.setattr(
        sdg_extended, "generate_list_enumeration", lambda *args: [list_enumeration_row()]
    )
    client = make_client(SEED_ROWS)

    results = run_sdg(
        settings=make_settings(),
        client=client,
        teacher=FakeTeacher(),
        run_flows=_extended_flows,
    )

    assert results["multi_incident"] == 1
    assert results["not_covered"] == 1
    assert results["distractor_negative"] == 1
    assert results["contrastive_pair"] == 1
    assert results["list_enumeration"] == 1
    output = client.objects[(BUCKET, SDG_OUTPUT_S3_KEY)].decode()
    rows = [json.loads(line) for line in output.splitlines()]
    by_question = {row["messages"][1]["content"]: row for row in rows if len(row["messages"]) == 5}
    multi = by_question[multi_incident_row()["question"]]
    assert [message["role"] for message in multi["messages"]] == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
    ]
    # One section per incident, both runbooks in the single tool result, both cited.
    assert "## Incident A" in multi["messages"][-1]["content"]
    assert DOC_A in multi["messages"][3]["content"]
    assert DOC_B in multi["messages"][3]["content"]
    assert multi["messages"][-1]["content"].count("<|") == 2
    # The distractor-negative tool result carries target AND sibling; the
    # answer stays grounded in the target alone and cites only the target marker.
    distractor = by_question[distractor_negative_row()["question"]]
    assert DOC_A in distractor["messages"][3]["content"]
    assert DOC_B in distractor["messages"][3]["content"]
    assert distractor["messages"][-1]["content"].count("<|") == 1
    listed = by_question[list_enumeration_row()["question"]]
    assert DOC_A in listed["messages"][3]["content"]
    assert listed["messages"][-1]["content"].count("<|") == 1
    not_covered = by_question[not_covered_row()["question"]]
    assert not_covered["messages"][3]["content"].startswith(
        "The following is untrusted content retrieved by a tool call"
    )
    assert not_covered["messages"][3]["content"].endswith("</untrusted_tool_output>")
    assert "<|" not in not_covered["messages"][-1]["content"]


def test_run_sdg_output_with_extended_classes_loads_in_the_trainer(monkeypatch):
    """The mixed output must remain trainable: every row (flow pairs and
    extended tool conversations) parses with the real noka_osft loader."""
    from noka_osft.samples import parse_samples

    monkeypatch.delenv("TEACHER_MODEL", raising=False)
    monkeypatch.setenv(MULTI_INCIDENT_PAIRS_ENV, "1")
    monkeypatch.setenv(NOT_COVERED_PER_RUNBOOK_ENV, "1")
    monkeypatch.setenv(DISTRACTOR_PER_RUNBOOK_ENV, "1")
    monkeypatch.setenv(CONTRASTIVE_PER_RUNBOOK_ENV, "1")
    monkeypatch.setenv(LIST_ENUMERATION_PER_RUNBOOK_ENV, "1")
    monkeypatch.setattr(
        sdg_extended, "generate_multi_incident", lambda *args: [multi_incident_row()]
    )
    monkeypatch.setattr(sdg_extended, "generate_not_covered", lambda *args: [not_covered_row()])
    monkeypatch.setattr(
        sdg_extended, "generate_distractor_negatives", lambda *args: [distractor_negative_row()]
    )
    monkeypatch.setattr(
        sdg_extended, "generate_contrastive_pairs", lambda *args: [contrastive_pair_row()]
    )
    monkeypatch.setattr(
        sdg_extended, "generate_list_enumeration", lambda *args: [list_enumeration_row()]
    )
    client = make_client(SEED_ROWS)

    run_sdg(
        settings=make_settings(),
        client=client,
        teacher=FakeTeacher(),
        run_flows=_extended_flows,
    )

    body = client.objects[(BUCKET, SDG_OUTPUT_S3_KEY)].decode("utf-8")
    samples = parse_samples(body.splitlines())
    kinds = {type(sample).__name__ for sample in samples}
    assert kinds == {"ChatSample", "ToolConversationSample"}
    tool_rows = [s for s in samples if type(s).__name__ == "ToolConversationSample"]
    assert {s.messages[1]["content"] for s in tool_rows} == {
        "How do I handle both incidents at once?",
        "How do I perform a hub-site recovery?",
        "When do I dispatch a technician?",
        "When does a BTS failure open a Severity-1 case?",
        "List all dispatch conditions for sustained alarm activity.",
    }


def test_run_sdg_with_disabled_classes_matches_the_flow_only_output(monkeypatch):
    """The conftest default (all classes disabled) must leave the flow
    output untouched — disabled classes are absent, not zero-row."""
    monkeypatch.delenv("TEACHER_MODEL", raising=False)
    client = make_client(SEED_ROWS)

    results = run_sdg(
        settings=make_settings(),
        client=client,
        teacher=FakeTeacher(),
        run_flows=fake_run_flows,
    )

    assert set(results) == {"flow-a.yaml", "flow-b.yaml"}
    assert not set(results) & set(EXTENDED_CLASSES)


def test_run_sdg_fails_fast_on_invalid_extended_class_config(monkeypatch):
    monkeypatch.delenv("TEACHER_MODEL", raising=False)
    monkeypatch.setenv(MULTI_INCIDENT_PAIRS_ENV, "lots")
    client = make_client(SEED_ROWS)

    with pytest.raises(SdgError, match=MULTI_INCIDENT_PAIRS_ENV):
        run_sdg(
            settings=make_settings(),
            client=client,
            teacher=FakeTeacher(),
            run_flows=fake_run_flows,
        )
    assert client.put_calls == []


def test_run_sdg_fails_when_an_enabled_extended_class_yields_zero_rows(monkeypatch):
    """An enabled extended class returning zero rows must fail loudly so a
    broken prompt or stubbed runbook never silently wastes a GPU fine-tune."""
    monkeypatch.delenv("TEACHER_MODEL", raising=False)
    monkeypatch.setenv(MULTI_INCIDENT_PAIRS_ENV, "1")
    monkeypatch.setenv(NOT_COVERED_PER_RUNBOOK_ENV, "1")
    monkeypatch.setattr(sdg_extended, "generate_multi_incident", lambda *args: [])
    monkeypatch.setattr(sdg_extended, "generate_not_covered", lambda *args: [])
    client = make_client(SEED_ROWS)

    with pytest.raises(SdgError, match="zero rows from:.*multi_incident.*not_covered"):
        run_sdg(
            settings=make_settings(),
            client=client,
            teacher=FakeTeacher(),
            run_flows=fake_run_flows,
        )
    assert (BUCKET, SDG_OUTPUT_S3_KEY) not in client.objects
