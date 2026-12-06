"""Unit tests for the RAGAS runner (heavy runner dependencies mocked).

The runner's job is wiring: fixture questions → BFF pairs → ragas
``evaluate`` against an OpenAI-compatible judge endpoint → per-metric
means written to ``--output``. Those seams are tested here with fake
``ragas``/``langchain_openai``/``datasets`` modules injected into
``sys.modules`` (the real ones are optional runner dependencies —
``uv sync --group runners`` — never installed for unit tests).
"""

import json
import math
import sys
import types

import pytest
from evals import ragas_runner
from evals.composite import RAGAS_METRICS

QUESTIONS = [{"id": "q1", "question": "site down?", "ground_truth": "check power"}]
PAIRS = [
    {
        "user_input": "site down?",
        "response": "check power",
        "retrieved_contexts": ["runbook: power"],
        "reference": "check power",
    }
]


@pytest.fixture
def patched_pipeline(monkeypatch):
    """Replace load_questions/build_eval_pairs/BffClient; record calls."""
    calls = {"bff_url": None}

    class FakeBffClient:
        def __init__(self, base_url):
            calls["bff_url"] = base_url

    monkeypatch.setattr(ragas_runner, "BffClient", FakeBffClient)
    monkeypatch.setattr(ragas_runner, "load_questions", lambda path=None: QUESTIONS)
    monkeypatch.setattr(ragas_runner, "build_eval_pairs", lambda questions, bff: PAIRS)
    return calls


def install_fake_runners(monkeypatch, evaluate_result):
    """Fake ragas/langchain_openai/datasets modules; record constructor kwargs."""
    seen = {"chat": [], "embeddings": [], "wrapped": [], "dataset": [], "evaluate": []}

    chat_module = types.ModuleType("langchain_openai")

    class FakeChatOpenAI:
        def __init__(self, **kwargs):
            seen["chat"].append(kwargs)

    class FakeOpenAIEmbeddings:
        def __init__(self, **kwargs):
            seen["embeddings"].append(kwargs)

    chat_module.ChatOpenAI = FakeChatOpenAI
    chat_module.OpenAIEmbeddings = FakeOpenAIEmbeddings
    monkeypatch.setitem(sys.modules, "langchain_openai", chat_module)

    ragas_module = types.ModuleType("ragas")
    ragas_module.evaluate = lambda dataset, llm=None, embeddings=None: (
        seen["evaluate"].append({"llm": llm, "embeddings": embeddings, "dataset": dataset}),
        evaluate_result,
    )[1]
    ragas_llms_module = types.ModuleType("ragas.llms")

    class FakeLangchainLLMWrapper:
        def __init__(self, wrapped):
            seen["wrapped"].append(wrapped)

    ragas_llms_module.LangchainLLMWrapper = FakeLangchainLLMWrapper
    monkeypatch.setitem(sys.modules, "ragas", ragas_module)
    monkeypatch.setitem(sys.modules, "ragas.llms", ragas_llms_module)

    datasets_module = types.ModuleType("datasets")

    class FakeDataset:
        @staticmethod
        def from_list(records):
            seen["dataset"].append(records)
            return records

    datasets_module.Dataset = FakeDataset
    monkeypatch.setitem(sys.modules, "datasets", datasets_module)
    return seen


def set_model_env(monkeypatch, **extra):
    monkeypatch.setenv("EVAL_MODEL_API_URL", "http://vllm:8000/v1")
    monkeypatch.setenv("EVAL_MODEL_NAME", "gpt-oss-20b")
    monkeypatch.delenv("EVAL_MODEL_API_KEY", raising=False)
    monkeypatch.delenv("EVAL_EMBEDDING_API_URL", raising=False)
    for name, value in extra.items():
        monkeypatch.setenv(name, value)


def test_mean_metric():
    assert ragas_runner._mean_metric([]) is None
    assert ragas_runner._mean_metric([0.5, 0.7]) == pytest.approx(0.6)
    # RAGAS emits NaN per-question scores when a metric does not apply:
    # the mean is over the finite scores only, not NaN.
    assert ragas_runner._mean_metric([math.nan, 1.0]) == pytest.approx(1.0)
    assert ragas_runner._mean_metric([math.nan]) is None


def test_main_returns_2_when_runners_missing(monkeypatch, patched_pipeline, capsys):
    # A None entry makes `import ragas` raise ImportError — the shape of
    # an environment without the runners group.
    monkeypatch.setitem(sys.modules, "ragas", None)
    code = ragas_runner.main(["--bff-url", "http://bff:8000", "--output", "/tmp/unused.json"])
    assert code == 2
    assert "uv sync --group runners" in capsys.readouterr().err


def test_main_scores_pairs_and_writes_output(monkeypatch, patched_pipeline, tmp_path):
    set_model_env(monkeypatch)
    scores = {name: [0.5, 1.0] for name in RAGAS_METRICS}
    seen = install_fake_runners(monkeypatch, scores)
    output = tmp_path / "ragas.json"

    code = ragas_runner.main(["--bff-url", "http://bff:8000", "--output", str(output)])

    assert code == 0
    assert json.loads(output.read_text()) == {name: 0.75 for name in RAGAS_METRICS}
    # The pairs built from the BFF are what ragas evaluates.
    assert seen["dataset"] == [PAIRS]
    assert seen["evaluate"][0]["llm"] is not None
    assert seen["evaluate"][0]["embeddings"] is None
    # Judge endpoint comes from the eval-model env.
    assert seen["chat"] == [
        {
            "base_url": "http://vllm:8000/v1",
            "model": "gpt-oss-20b",
            "api_key": "EMPTY",
        }
    ]


def test_main_filters_non_finite_scores(monkeypatch, patched_pipeline, tmp_path):
    set_model_env(monkeypatch)
    scores = {name: [math.nan, 0.5] for name in RAGAS_METRICS}
    install_fake_runners(monkeypatch, scores)
    output = tmp_path / "ragas.json"

    code = ragas_runner.main(["--bff-url", "http://bff:8000", "--output", str(output)])

    assert code == 0
    assert json.loads(output.read_text()) == {name: 0.5 for name in RAGAS_METRICS}


def test_main_passes_judge_flags_and_embeddings(monkeypatch, patched_pipeline, tmp_path):
    set_model_env(
        monkeypatch,
        EVAL_MODEL_API_KEY="sk-test",
        EVAL_EMBEDDING_API_URL="http://vllm:8001/v1",
        EVAL_EMBEDDING_MODEL="otel-109m",
        EVAL_EMBEDDING_API_KEY="sk-embed",
    )
    seen = install_fake_runners(monkeypatch, {name: [1.0] for name in RAGAS_METRICS})
    output = tmp_path / "ragas.json"

    code = ragas_runner.main(
        [
            "--bff-url",
            "http://bff:8000",
            "--output",
            str(output),
            "--model-api-url",
            "http://override:9000/v1",
            "--model-name",
            "override-model",
        ]
    )

    assert code == 0
    # CLI flags override the env-provided judge endpoint.
    assert seen["chat"] == [
        {"base_url": "http://override:9000/v1", "model": "override-model", "api_key": "sk-test"}
    ]
    # A configured embedding endpoint is used for the RAGAS embeddings leg.
    assert seen["embeddings"] == [
        {
            "base_url": "http://vllm:8001/v1",
            "model": "otel-109m",
            "api_key": "sk-embed",
            "check_embedding_ctx_length": False,
        }
    ]
    assert seen["evaluate"][0]["embeddings"] is not None
