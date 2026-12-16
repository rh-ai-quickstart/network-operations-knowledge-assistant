"""SDG runner unit tests.

S3 and the teacher are doubled (FakeS3Client / FakeTeacher); the
flow-resolution tests at the bottom run against the real sdg_hub —
``make setup`` installs bootstrap's sdg extra, the same one the
Containerfile bakes into the job image.
"""

import hashlib
import json
from pathlib import Path

import pytest
from bootstrap.sdg_run import (
    FLOW_NAMES,
    ICL_EXAMPLE,
    SDG_OUTPUT_S3_KEY,
    SdgError,
    _flow_yaml_path,
    reuse_dataset,
    run_sdg,
)
from common.s4 import S4Settings

from tests.fake_s3 import ClientError, FakeS3Client

BUCKET = "test-bucket"
FT_DATASET_KEY = "sdg/ft_dataset.jsonl"

SEED_ROWS = [
    {"document": "# runbook one\n\nbody", "document_outline": "runbook one", "domain": "core"},
    {"document": "# runbook two\n\nbody", "document_outline": "runbook two", "domain": "ran"},
]


class _FakeModels:
    def __init__(
        self,
        healthy: bool,
        fail_probes: int = 0,
        served_id: str = "openai/gpt-oss-120b",
    ) -> None:
        self.healthy = healthy
        self.fail_probes = fail_probes
        self.served_id = served_id
        self.probes = 0

    def list(self) -> list:
        self.probes += 1
        if not self.healthy or self.probes <= self.fail_probes:
            raise RuntimeError("connection refused")
        return [{"id": self.served_id}]


class FakeTeacher:
    """OpenAI-compatible teacher double (models.list() is the health probe;
    served_id is what its /models answer must contain — the runner checks
    it against TEACHER_MODEL)."""

    def __init__(
        self,
        healthy: bool = True,
        fail_probes: int = 0,
        served_id: str = "openai/gpt-oss-120b",
    ) -> None:
        self.models = _FakeModels(healthy, fail_probes, served_id)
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

    Rows carry the shape the real flows output — the seed document next
    to the generated question/response — which run_sdg's content guards
    validate and the mixing step converts to messages rows."""
    assert teacher.models.probes >= 1  # the runner probed the teacher first
    flow_a = [
        {
            "document": row["document"],
            "question": f"summarize {i}",
            "response": "summary",
        }
        for i, row in enumerate(seed_rows)
    ]
    return {
        "flow-a.yaml": flow_a,
        "flow-b.yaml": [{"document": "runbook body", "question": "qa", "response": "answer"}],
    }


def test_run_sdg_writes_concatenated_output_to_s4(monkeypatch):
    client = make_client(SEED_ROWS)
    monkeypatch.delenv("TEACHER_MODEL", raising=False)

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
    # OpenAI messages format: the generated question is the user turn (the
    # mixing step — audit S-01; see tests/test_sdg_osft_contract.py).
    assert rows[0] == {
        "messages": [
            {"role": "user", "content": "summarize 0"},
            {"role": "assistant", "content": "summary"},
        ]
    }
    assert rows[-1] == {
        "messages": [
            {"role": "user", "content": "qa"},
            {"role": "assistant", "content": "answer"},
        ]
    }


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


def test_run_sdg_omits_seed_hint_when_the_fetch_fails_for_other_reasons():
    # AccessDenied means the fetch failed, not a missing dataset — the
    # seed-corpus hint must not appear.
    client = make_client(SEED_ROWS)

    def access_denied(Bucket, Key):  # noqa: N803
        raise ClientError({"Error": {"Code": "AccessDenied"}}, "GetObject")

    client.get_object = access_denied

    with pytest.raises(SdgError) as excinfo:
        run_sdg(
            settings=make_settings(),
            client=client,
            teacher=FakeTeacher(),
            run_flows=fake_run_flows,
        )
    assert "cannot read the FT dataset" in str(excinfo.value)
    assert "seed-corpus" not in str(excinfo.value)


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
    assert (BUCKET, SDG_OUTPUT_S3_KEY) not in client.objects


def test_run_sdg_fails_fast_when_the_teacher_does_not_serve_the_configured_model(monkeypatch):
    """A healthy endpoint serving the wrong model must fail the run at the
    probe — not hours later as a raw LiteLLM traceback deep inside
    generation — and the error must name where the model is configured."""
    monkeypatch.delenv("TEACHER_MODEL", raising=False)
    client = make_client(SEED_ROWS)

    with pytest.raises(SdgError, match="does not serve") as excinfo:
        run_sdg(
            settings=make_settings(),
            client=client,
            teacher=FakeTeacher(served_id="some-other-model"),
            run_flows=fake_run_flows,
        )
    assert "openai/gpt-oss-120b" in str(excinfo.value)
    assert "TEACHER_MODEL" in str(excinfo.value)
    assert client.put_calls == []


def test_run_sdg_refuses_to_overwrite_when_every_flow_generates_zero_rows(monkeypatch):
    client = make_client(SEED_ROWS)
    monkeypatch.delenv("TEACHER_MODEL", raising=False)

    with pytest.raises(SdgError, match="zero rows from: flow-a.yaml"):
        run_sdg(
            settings=make_settings(),
            client=client,
            teacher=FakeTeacher(),
            run_flows=lambda seed_rows, teacher: {"flow-a.yaml": []},
        )
    assert client.put_calls == []


def test_run_sdg_refuses_to_overwrite_when_one_flow_generates_zero_rows(monkeypatch):
    """A single empty flow must fail the run, not silently truncate the
    training set by overwriting the previous output with the remainder."""
    monkeypatch.delenv("TEACHER_MODEL", raising=False)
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
    assert client.put_calls == []
    previous = client.objects[(BUCKET, SDG_OUTPUT_S3_KEY)].decode("utf-8")
    assert "previous good output" in previous


def test_run_sdg_refuses_to_overwrite_when_rows_have_empty_completions(monkeypatch):
    """The zero-row guard is not enough: sdg_hub 0.9.3's response
    extractor downgrades a None teacher response to "" with only a
    warning, so a flow can return non-empty rows whose generated columns
    are blank. Those must fail the run, not train the OSFT step on empty
    strings."""
    monkeypatch.delenv("TEACHER_MODEL", raising=False)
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
    assert client.put_calls == []
    previous = client.objects[(BUCKET, SDG_OUTPUT_S3_KEY)].decode("utf-8")
    assert "previous good output" in previous


def test_run_sdg_refuses_to_overwrite_when_a_flow_keeps_too_few_seed_rows(monkeypatch):
    """sdg_hub 0.9.3's TagParserBlock returns [] for an unparseable teacher
    completion and every knowledge-infusion flow ends with a faithfulness
    filter, so a garbage teacher yields shrunken-but-valid rows that pass
    the zero-row and blank-column guards. A flow below the seed-row floor
    must fail the run instead of training on a sliver of the corpus."""
    monkeypatch.delenv("TEACHER_MODEL", raising=False)
    seed_rows = SEED_ROWS * 5  # 10 rows -> floor max(1, 10 * 0.25) = 2
    client = make_client(seed_rows)
    client._put(
        BUCKET,
        SDG_OUTPUT_S3_KEY,
        b'{"question": "previous good output", "response": "answer"}\n',
    )

    with pytest.raises(
        SdgError,
        match=r"seed-row floor: flow-a\.yaml \(1 of 10 seed rows\)",
    ):
        run_sdg(
            settings=make_settings(),
            client=client,
            teacher=FakeTeacher(),
            run_flows=lambda seed_rows, teacher: {
                "flow-a.yaml": [{"question": "only row", "response": "answer"}],
            },
        )
    assert client.put_calls == []
    previous = client.objects[(BUCKET, SDG_OUTPUT_S3_KEY)].decode("utf-8")
    assert "previous good output" in previous


def test_run_sdg_allows_a_flow_that_legitimately_filters_rows(monkeypatch):
    """The floor is a fraction, not equality: the flows' faithfulness
    filter legitimately drops rows, so a flow keeping a healthy share of
    the seed rows must pass — a strict >= would fail every real run."""
    monkeypatch.delenv("TEACHER_MODEL", raising=False)
    seed_rows = SEED_ROWS * 5  # 10 rows -> floor 2; 5 kept is above it
    client = make_client(seed_rows)

    results = run_sdg(
        settings=make_settings(),
        client=client,
        teacher=FakeTeacher(),
        run_flows=lambda seed_rows, teacher: {
            "flow-a.yaml": [{"question": f"question {i}", "response": "answer"} for i in range(5)],
        },
    )

    assert results == {"flow-a.yaml": 5}
    assert (BUCKET, SDG_OUTPUT_S3_KEY) in client.objects


def test_run_sdg_retries_until_the_teacher_becomes_healthy(monkeypatch):
    monkeypatch.delenv("TEACHER_MODEL", raising=False)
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


@pytest.mark.parametrize("api_key", [None, "teacher-test-key"])
def test_teacher_client_reads_api_base_env(monkeypatch, api_key):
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

    if api_key is None:
        monkeypatch.delenv("TEACHER_API_KEY", raising=False)
    else:
        monkeypatch.setenv("TEACHER_API_KEY", api_key)

    from bootstrap.sdg_run import _teacher_client

    teacher = _teacher_client()
    assert isinstance(teacher, FakeOpenAI)
    assert constructed["base_url"] == "http://teacher-chart:80/v1"
    assert constructed["api_key"] == (api_key or "EMPTY")


def test_run_flows_wires_the_teacher_and_icl_columns_into_every_flow(monkeypatch):
    """_run_flows is the production collaborator every other test doubles
    out — this one runs it, against injected fake sdg_hub/datasets modules
    (the same trick test_teacher_client_reads_api_base_env uses for
    openai), and asserts the wiring the doubles never exercised: every
    flow is built from its bundled flow.yaml path, gets set_model_config
    with the teacher's base_url and the LiteLLM model string, and the
    seed dataset reaching generate() carries the broadcast icl_* columns
    next to the seed columns."""
    import sys
    import types

    import bootstrap.sdg_run as sdg_run

    class FakeDataset:
        def __init__(self, rows: list[dict]) -> None:
            self.rows = rows

        @staticmethod
        def from_list(rows: list[dict]) -> "FakeDataset":
            return FakeDataset(rows)

        def to_list(self) -> list[dict]:
            return list(self.rows)

    class FakeFlow:
        instances: list["FakeFlow"] = []

        def __init__(self, yaml_path: str) -> None:
            self.yaml_path = yaml_path
            self.blocks = [types.SimpleNamespace(max_tokens=256, n=50)]
            self.model_config = None
            self.generated_from = None

        @classmethod
        def from_yaml(cls, yaml_path: str) -> "FakeFlow":
            flow = cls(yaml_path)
            cls.instances.append(flow)
            return flow

        def set_model_config(self, **kwargs) -> None:
            self.model_config = kwargs

        def generate(self, dataset: FakeDataset) -> FakeDataset:
            self.generated_from = dataset
            return FakeDataset(
                [
                    {
                        "question": f"question {i}",
                        "response": "answer",
                        "icl_document": row["icl_document"],
                    }
                    for i, row in enumerate(dataset.rows)
                ]
            )

    fake_sdg_hub = types.ModuleType("sdg_hub")
    fake_sdg_hub.Flow = FakeFlow
    fake_sdg_hub.__file__ = "/fake/sdg_hub/__init__.py"
    fake_datasets = types.ModuleType("datasets")
    fake_datasets.Dataset = FakeDataset
    monkeypatch.setitem(sys.modules, "sdg_hub", fake_sdg_hub)
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets)
    monkeypatch.setenv("TEACHER_MODEL", "openai/gpt-oss-120b")
    monkeypatch.setenv("TEACHER_API_KEY", "teacher-test-key")
    monkeypatch.setenv("SDG_LITELLM_TIMEOUT", "720")
    monkeypatch.setenv("SDG_MAX_COMPLETIONS_PER_PROMPT", "1")

    generated = sdg_run._run_flows(SEED_ROWS, FakeTeacher())

    assert set(generated) == set(FLOW_NAMES)
    assert len(FakeFlow.instances) == len(FLOW_NAMES)
    for flow in FakeFlow.instances:
        # Resolved against the installed package path, not the cwd.
        assert flow.yaml_path.startswith("/fake/sdg_hub/flows/")
        assert flow.model_config == {
            "model": "hosted_vllm/openai/gpt-oss-120b",
            "api_base": "http://teacher-test:80/v1",  # str(teacher.base_url)
            "api_key": "teacher-test-key",
            "timeout": 720,
        }
        assert flow.blocks[0].max_tokens == sdg_run.MIN_LLM_COMPLETION_TOKENS
        assert flow.blocks[0].n == 1
        # The icl_* columns are broadcast next to the seed columns.
        assert len(flow.generated_from.rows) == len(SEED_ROWS)
        assert all(
            row["icl_query_1"] == ICL_EXAMPLE["icl_query_1"] for row in flow.generated_from.rows
        )
        assert all("document" in row for row in flow.generated_from.rows)
    # Generated rows carry the columns run_sdg's output guards check.
    assert all(
        row["question"] and row["response"] for flow_rows in generated.values() for row in flow_rows
    )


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


def test_sdg_resumes_completed_batches_after_timeout(monkeypatch):
    from bootstrap import sdg_run

    # Importing litellm (the flow tests above, when the sdg extra is
    # installed) leaves TEACHER_MODEL set in the process env; the probe
    # check must see the default, not that leftover.
    monkeypatch.delenv("TEACHER_MODEL", raising=False)
    monkeypatch.setenv(sdg_run.COMPACT_TEACHER_ENV, "false")
    client = make_client(SEED_ROWS)
    processed = []

    def generate(seed_rows, teacher, *, budget=None):
        processed.append(seed_rows[0]["domain"])
        if len(processed) == 2:
            raise TimeoutError("teacher timed out")
        return {
            name: [{"question": "What failed?", "response": "The link."}]
            for name in sdg_run.FLOW_NAMES
        }

    monkeypatch.setattr(sdg_run, "SEED_BATCH_SIZE", 1)
    monkeypatch.setattr(sdg_run, "_run_flows", generate)
    with pytest.raises(TimeoutError):
        run_sdg(settings=make_settings(), client=client, teacher=FakeTeacher())

    counts = run_sdg(settings=make_settings(), client=client, teacher=FakeTeacher())
    assert processed == ["core", "ran", "ran"]
    assert counts == dict.fromkeys(sdg_run.FLOW_NAMES, 2)


def test_sdg_does_not_cache_an_empty_batch(monkeypatch):
    """A 0-row flow output must not be checkpointed.

    ``_degenerate_row_count([]) == 0``, so the old degenerate-row guard
    counted an all-empty batch as clean and cached it — every retry then
    reused the empty batch instead of re-running generation.
    """
    from bootstrap import sdg_run

    # Same litellm env leftover as the resume test above.
    monkeypatch.delenv("TEACHER_MODEL", raising=False)
    monkeypatch.setenv(sdg_run.COMPACT_TEACHER_ENV, "false")
    client = make_client(SEED_ROWS)
    generated_batches: list[str] = []

    def generate(seed_rows, teacher, *, budget=None):
        generated_batches.append(seed_rows[0]["domain"])
        if len(generated_batches) == 1:
            # Teacher hiccup: every flow produced zero rows.
            return {name: [] for name in sdg_run.FLOW_NAMES}
        return {
            name: [{"question": "What failed?", "response": "The link."}]
            for name in sdg_run.FLOW_NAMES
        }

    monkeypatch.setattr(sdg_run, "SEED_BATCH_SIZE", 1)
    monkeypatch.setattr(sdg_run, "_run_flows", generate)

    counts = run_sdg(settings=make_settings(), client=client, teacher=FakeTeacher())
    assert counts == dict.fromkeys(sdg_run.FLOW_NAMES, 1)  # only the second batch

    # The retry regenerates the empty first batch instead of reusing it.
    counts = run_sdg(settings=make_settings(), client=client, teacher=FakeTeacher())
    assert generated_batches == ["core", "ran", "core"]
    assert counts == dict.fromkeys(sdg_run.FLOW_NAMES, 2)


@pytest.mark.parametrize(
    "body",
    [
        b"",
        b"invalid",
        b"null",
        b'{"document":"doc","question":"q"}',
        # The legacy raw SDG shape: not trainable as-is (audit S-01).
        b'{"document":"doc","question":"q","response":"a"}',
        # Messages rows missing the assistant turn.
        b'{"messages":[{"role":"user","content":"q"}]}',
        # Messages rows with blank user content.
        b'{"messages":[{"role":"user","content":"  "},{"role":"assistant","content":"a"}]}',
        # Multi-turn rows: the trainer (noka_osft.samples) rejects them
        # at GPU time, so reuse must reject them up front.
        b'{"messages":[{"role":"user","content":"q"},{"role":"assistant","content":"a"},'
        b'{"role":"user","content":"again"}]}',
        # A system turn is outside the exact 2-turn schema run-sdg writes.
        b'{"messages":[{"role":"system","content":"s"},{"role":"user","content":"q"},'
        b'{"role":"assistant","content":"a"}]}',
        # Turns in the wrong order.
        b'{"messages":[{"role":"assistant","content":"a"},{"role":"user","content":"q"}]}',
    ],
)
def test_reuse_rejects_invalid_dataset_before_publishing(body):
    client = FakeS3Client()
    client.objects[(BUCKET, SDG_OUTPUT_S3_KEY)] = body
    with pytest.raises(SdgError):
        reuse_dataset(SDG_OUTPUT_S3_KEY, make_settings(), client)
    assert not client.put_calls


def test_reuse_names_the_expected_schema_for_a_raw_sdg_dataset():
    client = FakeS3Client()
    client.objects[(BUCKET, SDG_OUTPUT_S3_KEY)] = b'{"document":"doc","response":"a"}'
    with pytest.raises(SdgError, match="run-sdg writes"):
        reuse_dataset(SDG_OUTPUT_S3_KEY, make_settings(), client)


def test_reuse_validates_and_passes_the_exact_snapshot_to_training(tmp_path, monkeypatch):
    from bootstrap import sdg_run

    client = FakeS3Client()
    body = b'{"messages":[{"role":"user","content":"q"},{"role":"assistant","content":"a"}]}'
    client.objects[(BUCKET, SDG_OUTPUT_S3_KEY)] = body
    monkeypatch.setenv("S4_BUCKET", BUCKET)
    monkeypatch.setattr(sdg_run, "s4_client", lambda _settings: client)
    output = tmp_path / "params" / "dataset"
    assert sdg_run.main(["--reuse-key", SDG_OUTPUT_S3_KEY, "--output-key-path", str(output)]) == 0

    client.objects[(BUCKET, SDG_OUTPUT_S3_KEY)] = b"new data"
    snapshot = output.read_text()
    assert snapshot == f"sdg/snapshots/{hashlib.sha256(body).hexdigest()}.jsonl"
    assert client.objects[(BUCKET, snapshot)] == body
