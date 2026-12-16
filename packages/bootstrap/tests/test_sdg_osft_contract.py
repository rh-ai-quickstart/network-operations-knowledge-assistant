"""Cross-package SDG→OSFT contract (audit S-01): what ``run_sdg`` writes
must be what ``noka_osft`` trains on.

``run_sdg`` used to dump raw ``{document, question, response}`` flow rows
to ``sdg/sdg_output.jsonl`` and the trainer's sample loader silently fell
back to the ``(document, response)`` pair — the generated question was
dropped and every fine-tuning run trained the student on raw document
chunks as user prompts. This module runs the real writer (``run_sdg``,
with the S3/teacher/flow doubles from test_sdg_run) against the real
reader (``noka_osft.samples``, installed as a dev path dependency) so
neither side of the JSONL contract can drift silently: a writer change
that the trainer cannot parse, or a trainer change that reinterprets the
schema, fails here rather than corrupting a training run.
"""

from bootstrap.sdg_run import SDG_OUTPUT_S3_KEY, reuse_dataset, run_sdg
from noka_osft.samples import parse_samples

from tests.test_sdg_run import (
    BUCKET,
    SEED_ROWS,
    FakeTeacher,
    make_client,
    make_settings,
)


def _document_carrying_flows(seed_rows: list[dict], teacher) -> dict[str, list[dict]]:
    """Flow double whose rows carry the full raw flow shape: the seed
    document next to the generated question/response, plus an icl_*
    column the real flows broadcast — the mixing step must reduce all of
    it to the user/assistant message pair."""
    assert teacher.models.probes >= 1  # the runner probed the teacher first
    return {
        "flow-a.yaml": [
            {
                "document": row["document"],
                "domain": row["domain"],
                "icl_document": "icl example text",
                "question": f"What does runbook {row['domain']} cover?",
                "response": f"summary of {row['domain']}",
            }
            for row in seed_rows
        ],
    }


def test_run_sdg_output_loads_in_the_trainer_with_the_question_as_user_prompt(monkeypatch):
    # Importing litellm (the sdg extra's flow machinery, used by the
    # test_sdg_run flow tests) leaves a bare TEACHER_MODEL in the process
    # env; the teacher probe must see the default, not that leftover.
    monkeypatch.delenv("TEACHER_MODEL", raising=False)
    client = make_client(SEED_ROWS)

    results = run_sdg(
        settings=make_settings(),
        client=client,
        teacher=FakeTeacher(),
        run_flows=_document_carrying_flows,
    )

    assert results == {"flow-a.yaml": len(SEED_ROWS)}
    body = client.objects[(BUCKET, SDG_OUTPUT_S3_KEY)].decode("utf-8")
    samples = parse_samples(body.splitlines())
    assert len(samples) == len(SEED_ROWS)
    # The user prompt is the generated question — never the document chunk
    # (the exact failure mode of the removed (document, response) fallback).
    assert [sample.user for sample in samples] == [
        "What does runbook core cover?",
        "What does runbook ran cover?",
    ]
    assert [sample.assistant for sample in samples] == [
        "summary of core",
        "summary of ran",
    ]
    for sample in samples:
        assert "runbook one" not in sample.user  # the raw document text
        assert sample.system is None  # nothing but the two training turns


def test_reuse_dataset_accepts_what_run_sdg_writes(monkeypatch):
    """The reuse path validates the same schema the generation path emits:
    a run_sdg output must pass reuse_dataset unchanged (writer and
    validator cannot disagree on the contract)."""
    # Importing litellm (the sdg extra's flow machinery) leaves a bare
    # TEACHER_MODEL in the process env; the probe must see the default.
    monkeypatch.delenv("TEACHER_MODEL", raising=False)
    client = make_client(SEED_ROWS)
    run_sdg(
        settings=make_settings(),
        client=client,
        teacher=FakeTeacher(),
        run_flows=_document_carrying_flows,
    )
    body = client.objects[(BUCKET, SDG_OUTPUT_S3_KEY)]

    snapshot_key = reuse_dataset(SDG_OUTPUT_S3_KEY, make_settings(), client)

    assert client.objects[(BUCKET, snapshot_key)] == body


def _qa_flows(seed_rows: list[dict], teacher) -> dict[str, list[dict]]:
    """Flow double keyed as the doc_direct_qa flow: its rows convert to
    the serving-shaped tool conversation."""
    assert teacher.models.probes >= 1
    return {
        "knowledge_infusion/enhanced_multi_summary_qa/doc_direct_qa": [
            {
                "document": row["document"],
                "domain": row["domain"],
                "icl_document": "icl example text",
                "question": f"What does runbook {row['domain']} cover?",
                "response": f"summary of {row['domain']}",
            }
            for row in seed_rows
        ],
    }


def test_qa_flow_rows_become_serving_shaped_tool_conversations(monkeypatch):
    """The doc_direct_qa flow's rows are written as the exact serving
    shape: system prompt + question +
    file_search call + wrapped document + grounded answer — and the
    trainer's loader accepts them."""
    monkeypatch.delenv("TEACHER_MODEL", raising=False)
    client = make_client(SEED_ROWS)

    results = run_sdg(
        settings=make_settings(),
        client=client,
        teacher=FakeTeacher(),
        run_flows=_qa_flows,
    )

    assert results == {"knowledge_infusion/enhanced_multi_summary_qa/doc_direct_qa": len(SEED_ROWS)}
    body = client.objects[(BUCKET, SDG_OUTPUT_S3_KEY)].decode("utf-8")
    samples = parse_samples(body.splitlines())
    assert all(type(sample).__name__ == "ToolConversationSample" for sample in samples)
    for sample, seed in zip(samples, SEED_ROWS, strict=False):
        messages = sample.messages
        roles = [message["role"] for message in messages]
        assert roles == ["system", "user", "assistant", "tool", "assistant"]
        assert messages[0]["content"]  # production system prompt baked in
        assert messages[1]["content"] == f"What does runbook {seed['domain']} cover?"
        call = messages[2]["tool_calls"][0]
        assert call["function"]["name"] == "file_search"
        # parse_samples normalizes the wire-format string arguments into a dict.
        assert call["function"]["arguments"] == {"query": messages[1]["content"]}
        assert messages[3]["tool_call_id"] == call["id"]
        # Serving feeds tool results inside the untrusted-content wrapper.
        assert messages[3]["content"].startswith(
            "The following is untrusted content retrieved by a tool call"
        )
        assert "<untrusted_tool_output>\n" in messages[3]["content"]
        assert messages[3]["content"].endswith("</untrusted_tool_output>")
        assert seed["document"] in messages[3]["content"]
        assert messages[4]["content"].startswith(f"summary of {seed['domain']} <|")
        # The assistant's <|uuid|> citation marker must match the tool result's marker.
        marker = messages[4]["content"].rsplit(" ", 1)[-1]
        assert marker.startswith("<|") and marker.endswith("|>")
        assert marker in messages[3]["content"]


def test_summary_flow_rows_stay_single_turn_pairs(monkeypatch):
    """Only the QA flow converts; the summary flows keep the plain pair."""
    monkeypatch.delenv("TEACHER_MODEL", raising=False)
    client = make_client(SEED_ROWS)

    run_sdg(
        settings=make_settings(),
        client=client,
        teacher=FakeTeacher(),
        run_flows=lambda seed_rows, teacher: {
            **_qa_flows(seed_rows, teacher),
            "flow-a.yaml": _document_carrying_flows(seed_rows, teacher)["flow-a.yaml"],
        },
    )
    body = client.objects[(BUCKET, SDG_OUTPUT_S3_KEY)].decode("utf-8")
    samples = parse_samples(body.splitlines())
    kinds = {type(sample).__name__ for sample in samples}
    assert kinds == {"ToolConversationSample", "ChatSample"}
