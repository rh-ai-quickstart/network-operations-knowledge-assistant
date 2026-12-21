"""The vLLM serving args pin greedy decoding.

openai/gpt-oss-20b ships a generation_config.json without
sampling keys, so vLLM (--generation-config auto, the default) samples at
temperature=1.0/top_p=1.0. At that temperature the fine-tuned model
intermittently emits its base-model refusal ("I'm sorry, I can't help
with that.") on legitimate on-topic questions — a fresh-session, random,
sampling-driven failure. The serving config must pin greedy decoding as
the server-side default for every rendering of the predictor.
"""

import json
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

CHART = Path(__file__).resolve().parents[3] / "chart"
HELM = shutil.which("helm")
GREEDY_TEMPERATURE = 0


def default_generation_config():
    values = yaml.safe_load((CHART / "values.yaml").read_text(encoding="utf-8"))
    args = values["llm-service"]["models"]["gpt-oss-20b"]["args"]
    return override_generation_config(args)


def render(*flags):
    if not HELM or not tuple((CHART / "charts").glob("ogx-ai-*.tgz")):
        pytest.skip("Helm and local chart dependencies are required")
    rendered = subprocess.run(
        [HELM, "template", "sampling-test", str(CHART), *flags],
        check=True,
        capture_output=True,
        text=True,
    )
    return {
        (resource["kind"], resource["metadata"]["name"]): resource
        for resource in yaml.safe_load_all(rendered.stdout)
        if resource and "spec" in resource
    }


def override_generation_config(args):
    index = args.index("--override-generation-config")
    return json.loads(args[index + 1])


def test_chart_default_pins_greedy_decoding_and_mild_repetition_penalty():
    config = default_generation_config()
    assert config["temperature"] == GREEDY_TEMPERATURE
    assert 1.0 < config["repetition_penalty"] <= 1.2


def test_base_serving_pins_greedy_decoding():
    resources = render()
    args = resources[("InferenceService", "gpt-oss-20b")]["spec"]["predictor"]["model"]["args"]
    assert override_generation_config(args) == default_generation_config()


def test_gpu_overlay_serving_pins_greedy_decoding():
    resources = render("-f", str(CHART / "values-gpu.yaml"))
    args = resources[("InferenceService", "gpt-oss-20b")]["spec"]["predictor"]["model"]["args"]
    assert override_generation_config(args) == default_generation_config()


def test_promoted_predictor_pins_greedy_decoding():
    resources = render(
        "-f",
        str(CHART / "values-gpu.yaml"),
        "--set",
        "serving.promotedCheckpointUri=s3://artifacts/models/openai/gpt-oss-20b/osft/ci",
        "--set",
        f"serving.promotedManifestSha256={'0' * 64}",
        "--set",
        "llm-service.models.gpt-oss-20b.enabled=false",
        "--set",
        "ogx-ai.models.noka-llm.url=http://gpt-oss-20b-vllm:80/v1",
    )
    containers = resources[("InferenceService", "gpt-oss-20b-tuned")]["spec"]["predictor"][
        "containers"
    ]
    (predictor,) = [c for c in containers if c["name"] == "kserve-container"]
    assert override_generation_config(predictor["args"]) == default_generation_config()
