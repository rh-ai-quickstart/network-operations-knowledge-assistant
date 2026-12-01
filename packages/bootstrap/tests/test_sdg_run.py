"""SDG runner unit tests.

S3 and the teacher are doubled (FakeS3Client / FakeTeacher); the
flow-resolution tests at the bottom run against the real sdg_hub —
``make setup`` installs bootstrap's sdg extra, the same one the
Containerfile bakes into the job image.
"""

import json
from pathlib import Path

import pytest
from bootstrap.s4 import S4Settings
from bootstrap.sdg_run import (
    FLOW_NAMES,
    ICL_EXAMPLE,
    SDG_OUTPUT_S3_KEY,
    SdgError,
    _flow_yaml_path,
    run_sdg,
)

from tests.fake_s3 import FakeS3Client

BUCKET = "test-bucket"
FT_DATASET_KEY = "sdg/ft_dataset.jsonl"

SEED_ROWS = [
    {"document": "# runbook one\n\nbody", "document_outline": "runbook one", "domain": "core"},
    {"document": "# runbook two\n\nbody", "document_outline": "runbook two", "domain": "ran"},
]


class _FakeModels:
    def __init__(self, healthy: bool) -> None:
        self.healthy = healthy
        self.probes = 0

    def list(self) -> list:
        self.probes += 1
        if not self.healthy:
            raise RuntimeError("connection refused")
        return [{"id": "gpt-oss-120b"}]


class FakeTeacher:
    """OpenAI-compatible teacher double (models.list() is the health probe)."""

    def __init__(self, healthy: bool = True) -> None:
        self.models = _FakeModels(healthy)
        self.base_url = "http://teacher-test:80/v1"


def make_settings() -> S4Settings:
    return S4Settings(
        endpoint="http://s4-test",
        access_key="key",
        secret_key="secret",
        bucket=BUCKET,
        secure=False,
    )


def make_client(seed_rows: list[dict] | None = None) -> FakeS3Client:
    client = FakeS3Client()
    client.create_bucket(BUCKET)
    if seed_rows is not None:
        body = "".join(json.dumps(row) + "\n" for row in seed_rows).encode("utf-8")
        client._put(BUCKET, FT_DATASET_KEY, body)
    return client


def fake_run_flows(seed_rows: list[dict], teacher) -> dict[str, list[dict]]:
    """Double of _run_flows: one generated row per seed row per flow."""
    assert teacher.models.probes >= 1  # the runner probed the teacher first
    flow_a = [
        {"instruction": f"summarize {i}", "completion": "summary"} for i, _ in enumerate(seed_rows)
    ]
    return {
        "flow-a.yaml": flow_a,
        "flow-b.yaml": [{"instruction": "qa", "completion": "answer"}],
    }


def test_run_sdg_writes_concatenated_output_to_s4():
    client = make_client(SEED_ROWS)

    results = run_sdg(
        settings=make_settings(),
        client=client,
        teacher=FakeTeacher(),
        run_flows=fake_run_flows,
    )

    assert results == {"flow-a.yaml": len(SEED_ROWS), "flow-b.yaml": 1}
    output = client.objects[(BUCKET, SDG_OUTPUT_S3_KEY)].decode("utf-8")
    rows = [json.loads(line) for line in output.splitlines()]
    assert len(rows) == len(SEED_ROWS) + 1
    assert rows[0] == {"instruction": "summarize 0", "completion": "summary"}
    assert rows[-1] == {"instruction": "qa", "completion": "answer"}


def test_run_sdg_raises_when_the_seed_dataset_is_missing():
    client = make_client(seed_rows=None)

    with pytest.raises(SdgError, match="seed-corpus"):
        run_sdg(
            settings=make_settings(),
            client=client,
            teacher=FakeTeacher(),
            run_flows=fake_run_flows,
        )
    assert (BUCKET, SDG_OUTPUT_S3_KEY) not in client.objects


def test_run_sdg_raises_when_the_seed_dataset_is_empty():
    client = make_client(seed_rows=[])

    with pytest.raises(SdgError, match="empty"):
        run_sdg(
            settings=make_settings(),
            client=client,
            teacher=FakeTeacher(),
            run_flows=fake_run_flows,
        )


def test_run_sdg_raises_when_the_teacher_never_becomes_healthy(monkeypatch):
    client = make_client(SEED_ROWS)
    monkeypatch.setenv("SDG_WAIT_SECONDS", "0")

    with pytest.raises(SdgError, match="teacher not ready"):
        run_sdg(
            settings=make_settings(),
            client=client,
            teacher=FakeTeacher(healthy=False),
            run_flows=fake_run_flows,
        )
    # Nothing generated, nothing uploaded.
    assert (BUCKET, SDG_OUTPUT_S3_KEY) not in client.objects


def test_run_sdg_refuses_to_overwrite_when_every_flow_generates_zero_rows():
    client = make_client(SEED_ROWS)

    with pytest.raises(SdgError, match="zero rows from: flow-a.yaml"):
        run_sdg(
            settings=make_settings(),
            client=client,
            teacher=FakeTeacher(),
            run_flows=lambda seed_rows, teacher: {"flow-a.yaml": []},
        )
    assert client.put_calls == []


def test_run_sdg_refuses_to_overwrite_when_one_flow_generates_zero_rows():
    """A single empty flow must fail the run, not silently truncate the
    training set by overwriting the previous output with the remainder."""
    client = make_client(SEED_ROWS)
    client._put(
        BUCKET,
        SDG_OUTPUT_S3_KEY,
        b'{"instruction": "previous good output", "completion": "answer"}\n',
    )

    with pytest.raises(SdgError, match="zero rows from: flow-b.yaml"):
        run_sdg(
            settings=make_settings(),
            client=client,
            teacher=FakeTeacher(),
            run_flows=lambda seed_rows, teacher: {
                "flow-a.yaml": [{"instruction": "qa", "completion": "answer"}],
                "flow-b.yaml": [],
            },
        )
    # The previous good output is untouched.
    assert client.put_calls == []
    previous = client.objects[(BUCKET, SDG_OUTPUT_S3_KEY)].decode("utf-8")
    assert "previous good output" in previous


# ─── Real sdg_hub (installed via make setup's --extra sdg) ─────────────
# These exist because the runner shipped broken against the locked
# sdg_hub 0.9.3: unit tests only ever exercised run_flows doubles, so the
# flat-file flow paths, the missing set_client API, and the flows' icl_*
# column requirements were never hit.


def test_flow_names_resolve_to_bundled_flow_yamls():
    """Every FLOW_NAMES entry must resolve to a real flow.yaml inside the
    installed sdg_hub (0.9.x layout: flows/<name>/flow.yaml directories;
    Flow.from_yaml resolves relative paths against the cwd only)."""
    for flow_name in FLOW_NAMES:
        assert Path(_flow_yaml_path(flow_name)).is_file(), flow_name


def test_flows_accept_the_prepared_seed_dataset_and_model_config():
    """The real flows must accept what _run_flows feeds them: the FT
    dataset schema plus the broadcast ICL example (generate() validates
    required columns up front), and set_model_config — the 0.9.x
    replacement for the removed set_client — must satisfy the LLM blocks."""
    from datasets import Dataset
    from sdg_hub import Flow

    seed = Dataset.from_list([{**row, **ICL_EXAMPLE} for row in SEED_ROWS])
    for flow_name in FLOW_NAMES:
        flow = Flow.from_yaml(_flow_yaml_path(flow_name))
        assert flow.validate_dataset(seed) == [], flow_name
        flow.set_model_config(
            model="hosted_vllm/openai/gpt-oss-120b",
            api_base="http://teacher-test:80/v1",
            api_key="EMPTY",
        )
        assert flow.is_model_config_set(), flow_name


def test_icl_example_is_required_by_at_least_one_flow():
    """The broadcast ICL example is load-bearing: without the icl_* columns
    at least one flow rejects the raw FT dataset schema."""
    from datasets import Dataset
    from sdg_hub import Flow

    ft_dataset_only = Dataset.from_list(SEED_ROWS)
    assert any(
        Flow.from_yaml(_flow_yaml_path(flow_name)).validate_dataset(ft_dataset_only)
        for flow_name in FLOW_NAMES
    )
