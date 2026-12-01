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
    def __init__(self, healthy: bool, fail_probes: int = 0) -> None:
        self.healthy = healthy
        self.fail_probes = fail_probes
        self.probes = 0

    def list(self) -> list:
        self.probes += 1
        if not self.healthy or self.probes <= self.fail_probes:
            raise RuntimeError("connection refused")
        return [{"id": "gpt-oss-120b"}]


class FakeTeacher:
    """OpenAI-compatible teacher double (models.list() is the health probe)."""

    def __init__(self, healthy: bool = True, fail_probes: int = 0) -> None:
        self.models = _FakeModels(healthy, fail_probes)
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
    """Double of _run_flows: one generated row per seed row per flow.

    Rows carry the generated columns the real flows output (question /
    response), which run_sdg's content guard validates."""
    assert teacher.models.probes >= 1  # the runner probed the teacher first
    flow_a = [
        {"question": f"summarize {i}", "response": "summary"} for i, _ in enumerate(seed_rows)
    ]
    return {
        "flow-a.yaml": flow_a,
        "flow-b.yaml": [{"question": "qa", "response": "answer"}],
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
    assert rows[0] == {"question": "summarize 0", "response": "summary"}
    assert rows[-1] == {"question": "qa", "response": "answer"}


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
                "flow-a.yaml": [{"question": "qa", "response": "answer"}],
                "flow-b.yaml": [],
            },
        )
    # The previous good output is untouched.
    assert client.put_calls == []
    previous = client.objects[(BUCKET, SDG_OUTPUT_S3_KEY)].decode("utf-8")
    assert "previous good output" in previous


def test_run_sdg_refuses_to_overwrite_when_rows_have_empty_completions():
    """The zero-row guard is not enough: sdg_hub 0.9.3's response
    extractor downgrades a None teacher response to "" with only a
    warning, so a flow can return non-empty rows whose generated columns
    are blank. Those must fail the run, not train the OSFT step on empty
    strings."""
    client = make_client(SEED_ROWS)
    client._put(
        BUCKET,
        SDG_OUTPUT_S3_KEY,
        b'{"question": "previous good output", "response": "answer"}\n',
    )

    with pytest.raises(
        SdgError,
        match=r"blank question/response in: flow-b\.yaml \(2 of 2 rows\)",
    ):
        run_sdg(
            settings=make_settings(),
            client=client,
            teacher=FakeTeacher(),
            run_flows=lambda seed_rows, teacher: {
                "flow-a.yaml": [{"question": "qa", "response": "answer"}],
                "flow-b.yaml": [
                    {"question": "q", "response": ""},  # extractor downgraded None
                    {"question": "   ", "response": "a"},  # whitespace-only
                ],
            },
        )
    # The previous good output is untouched.
    assert client.put_calls == []
    previous = client.objects[(BUCKET, SDG_OUTPUT_S3_KEY)].decode("utf-8")
    assert "previous good output" in previous


def test_run_sdg_retries_until_the_teacher_becomes_healthy(monkeypatch):
    """The normal production path: the first probes fail (vLLM is still
    downloading weights) and a later one succeeds — the runner must sleep
    and retry, not raise on first failure."""
    import bootstrap.sdg_run as sdg_run

    monkeypatch.setattr(sdg_run, "POLL_INTERVAL_SECONDS", 0)
    client = make_client(SEED_ROWS)
    teacher = FakeTeacher(fail_probes=3)

    results = run_sdg(
        settings=make_settings(),
        client=client,
        teacher=teacher,
        run_flows=fake_run_flows,
    )

    # Three failed probes retried, the fourth succeeded.
    assert teacher.models.probes == 4
    assert results == {"flow-a.yaml": len(SEED_ROWS), "flow-b.yaml": 1}
    assert (BUCKET, SDG_OUTPUT_S3_KEY) in client.objects


def test_run_sdg_names_the_line_of_a_malformed_seed_row():
    client = make_client()
    client._put(BUCKET, FT_DATASET_KEY, b'{"document": "ok"}\n{not json}\n')

    with pytest.raises(SdgError, match=r"malformed JSON.*line 2"):
        run_sdg(
            settings=make_settings(),
            client=client,
            teacher=FakeTeacher(),
            run_flows=fake_run_flows,
        )
    assert (BUCKET, SDG_OUTPUT_S3_KEY) not in client.objects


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


# ─── Env → client/model wiring (the path the Job actually takes) ────────


def test_litellm_model_string_reads_teacher_model_env(monkeypatch):
    """The flows' LLM blocks get their model from TEACHER_MODEL: a teacher
    swap must be a one-env-var change, not an edit inside sdg_run."""
    from bootstrap.sdg_run import _litellm_model_string

    monkeypatch.delenv("TEACHER_MODEL", raising=False)
    assert _litellm_model_string() == "hosted_vllm/openai/gpt-oss-120b"

    monkeypatch.setenv("TEACHER_MODEL", "openai/gpt-oss-120b-v2")
    assert _litellm_model_string() == "hosted_vllm/openai/gpt-oss-120b-v2"


def test_teacher_client_reads_api_base_env(monkeypatch):
    """_teacher_client builds the OpenAI client from VLLM_API_BASE (the
    chart's sdg.teacherUrl); a wrong URL would otherwise be hardcoded."""
    import sys
    import types

    constructed = {}

    class FakeOpenAI:
        def __init__(self, base_url, api_key):
            constructed["base_url"] = base_url
            constructed["api_key"] = api_key

    fake_module = types.ModuleType("openai")
    fake_module.OpenAI = FakeOpenAI
    monkeypatch.setitem(sys.modules, "openai", fake_module)
    monkeypatch.setenv("VLLM_API_BASE", "http://teacher-chart:80/v1")

    from bootstrap.sdg_run import _teacher_client

    teacher = _teacher_client()
    assert isinstance(teacher, FakeOpenAI)
    assert constructed["base_url"] == "http://teacher-chart:80/v1"
    assert constructed["api_key"] == "EMPTY"


def test_run_sdg_fails_fast_when_the_probe_gets_a_permanent_4xx(monkeypatch):
    """An HTTP 4xx from the probe (wrong URL, auth failure) is a
    misconfiguration: retrying it for the full 30-minute budget only
    delays the inevitable failure. The runner must raise immediately."""
    import types

    import bootstrap.sdg_run as sdg_run

    class _StatusModels:
        """Probe double raising an openai-APIStatusError-shaped error
        (``status_code`` attribute) on every call."""

        def __init__(self, status_code: int, message: str) -> None:
            self.status_code = status_code
            self.message = message
            self.probes = 0

        def list(self) -> list:
            self.probes += 1
            error = RuntimeError(self.message)
            error.status_code = self.status_code
            raise error

    monkeypatch.setattr(sdg_run, "POLL_INTERVAL_SECONDS", 0)
    client = make_client(SEED_ROWS)

    # 404: permanent — one probe, immediate failure, no sleep loop.
    permanent = _StatusModels(404, "404 page not found")
    with pytest.raises(SdgError, match="permanent"):
        run_sdg(
            settings=make_settings(),
            client=client,
            teacher=types.SimpleNamespace(models=permanent),
            run_flows=fake_run_flows,
        )
    assert permanent.probes == 1
    assert client.put_calls == []

    # 503: transient — still retried until the deadline, not failed fast.
    transient = _StatusModels(503, "service unavailable")
    monkeypatch.setenv("SDG_WAIT_SECONDS", "0")
    with pytest.raises(SdgError, match="teacher not ready"):
        run_sdg(
            settings=make_settings(),
            client=client,
            teacher=types.SimpleNamespace(models=transient),
            run_flows=fake_run_flows,
        )
    assert transient.probes >= 1
