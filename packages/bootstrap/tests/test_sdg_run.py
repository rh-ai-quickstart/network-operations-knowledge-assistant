"""SDG runner unit tests (FakeS3Client + doubles; no sdg_hub/network)."""

import json

import pytest
from bootstrap.s4 import S4Settings
from bootstrap.sdg_run import SDG_OUTPUT_S3_KEY, SdgError, run_sdg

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


def test_run_sdg_refuses_to_overwrite_with_empty_output():
    client = make_client(SEED_ROWS)

    with pytest.raises(SdgError, match="empty SDG output"):
        run_sdg(
            settings=make_settings(),
            client=client,
            teacher=FakeTeacher(),
            run_flows=lambda seed_rows, teacher: {"flow-a.yaml": []},
        )
    assert client.put_calls == []
