"""Unit tests for run_lm_eval.sh (lm-eval itself faked).

The script's contract is the wiring around lm-eval: BASE_URL/MODEL
configuration, the ``--model_args`` it hands lm-eval, and normalizing
lm-eval's timestamped, nested ``results_*.json`` output to the stable
``$OUTPUT_DIR/results.json`` path the promotion gate reads. lm-eval is
replaced with a fake command (``LM_EVAL_CMD``) that records its argv and
writes result files under ``--output_path``.
"""

import json
import os
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / "run_lm_eval.sh"

FAKE_LM_EVAL = """\
#!/usr/bin/env bash
# Records argv to $RECORD_FILE, then writes result files under --output_path.
set -euo pipefail
printf '%s\\n' "$@" > "$RECORD_FILE"
out=""
args=("$@")
for ((i = 0; i < $#; i++)); do
  if [[ "${args[$i]}" == "--output_path" ]]; then
    out="${args[$((i + 1))]}"
  fi
done
mkdir -p "$out/m-gpt-oss-20b"
echo '{"results": {"telecom_qa": {"acc,none": 0.8}}}' \\
  > "$out/m-gpt-oss-20b/results_20261206_120000.json"
"""


def write_fake_lm_eval(tmp_path, body=FAKE_LM_EVAL):
    fake = tmp_path / "fake_lm_eval.sh"
    fake.write_text(body)
    fake.chmod(0o755)
    return fake


def run_script(tmp_path, fake_cmd, *, script_env=None, positional=()):
    """Run run_lm_eval.sh with the fake lm-eval; return CompletedProcess."""
    record = tmp_path / "argv.txt"
    output_dir = tmp_path / "eval-results"
    env = dict(os.environ)
    env.pop("BASE_URL", None)
    env.pop("MODEL_NAME", None)
    env.update(
        {
            "LM_EVAL_CMD": f"bash {fake_cmd}",
            "OUTPUT_DIR": str(output_dir),
            "RECORD_FILE": str(record),
        }
    )
    env.update(script_env or {})
    completed = subprocess.run(
        ["bash", str(SCRIPT), *positional],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    completed.record = record
    completed.output_dir = output_dir
    return completed


def recorded_args(record):
    return record.read_text().splitlines()


def test_normalizes_base_url_and_writes_stable_results_path(tmp_path):
    # A caller's trailing "/" and "/v1" must not double up the
    # /v1/completions path lm-eval is pointed at.
    completed = run_script(
        tmp_path, write_fake_lm_eval(tmp_path), positional=["http://llama:8080/v1/"]
    )

    assert completed.returncode == 0, completed.stderr
    args = recorded_args(completed.record)
    model_args = args[args.index("--model_args") + 1]
    assert model_args == "base_url=http://llama:8080/v1/completions,model=gpt-oss-20b"
    assert "--limit" in args
    assert "50" == args[args.index("--limit") + 1]
    results = completed.output_dir / "results.json"
    assert json.loads(results.read_text())["results"]["telecom_qa"]["acc,none"] == 0.8
    assert "results.json" in completed.stdout


def test_configuration_from_env_vars(tmp_path):
    # BASE_URL/MODEL_NAME env: the documented no-argument invocation.
    completed = run_script(
        tmp_path,
        write_fake_lm_eval(tmp_path),
        script_env={"BASE_URL": "http://llama-server:8080", "MODEL_NAME": "test-model"},
    )

    assert completed.returncode == 0, completed.stderr
    args = recorded_args(completed.record)
    model_args = args[args.index("--model_args") + 1]
    assert model_args == "base_url=http://llama-server:8080/v1/completions,model=test-model"


def test_positional_arguments_override_env(tmp_path):
    completed = run_script(
        tmp_path,
        write_fake_lm_eval(tmp_path),
        script_env={"BASE_URL": "http://env-host:8080", "MODEL_NAME": "env-model"},
        positional=["http://arg-host:8080", "arg-model"],
    )

    assert completed.returncode == 0, completed.stderr
    args = recorded_args(completed.record)
    model_args = args[args.index("--model_args") + 1]
    assert model_args == "base_url=http://arg-host:8080/v1/completions,model=arg-model"


def test_exposes_the_newest_results_file(tmp_path):
    # OUTPUT_DIR may be reused: the newest results_*.json wins.
    fake = write_fake_lm_eval(
        tmp_path,
        FAKE_LM_EVAL + 'echo \'{"results": {"telecom_qa": {"acc,none": 0.6}}}\' \\\n'
        '  > "$out/m-gpt-oss-20b/results_20251206_120000.json"\n'
        'touch -d "2020-01-01 00:00" "$out/m-gpt-oss-20b/results_20251206_120000.json"\n',
    )
    completed = run_script(tmp_path, fake)

    assert completed.returncode == 0, completed.stderr
    results = json.loads((completed.output_dir / "results.json").read_text())
    assert results["results"]["telecom_qa"]["acc,none"] == 0.8
    assert "results_20261206_120000.json" in completed.stdout


def test_fails_loudly_when_no_results_file_is_written(tmp_path):
    fake = write_fake_lm_eval(
        tmp_path,
        '#!/usr/bin/env bash\nprintf \'%s\\n\' "$@" > "$RECORD_FILE"\nexit 0\n',
    )
    completed = run_script(tmp_path, fake)

    assert completed.returncode == 1
    assert "no lm-eval results" in completed.stderr
    assert not (completed.output_dir / "results.json").exists()
