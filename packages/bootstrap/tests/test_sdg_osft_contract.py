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


def test_run_sdg_output_loads_in_the_trainer_with_the_question_as_user_prompt():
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


def test_reuse_dataset_accepts_what_run_sdg_writes():
    """The reuse path validates the same schema the generation path emits:
    a run_sdg output must pass reuse_dataset unchanged (writer and
    validator cannot disagree on the contract)."""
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
