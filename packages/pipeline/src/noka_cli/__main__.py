"""Run preflight, compile a deployment manifest, or bring the chatbot up."""

import argparse
import os
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import URLError

from botocore.exceptions import BotoCoreError, ClientError
from noka_pipeline.compile import GATE_MANIFEST, TRAIN_MANIFEST, config_from_values
from noka_pipeline.up_pipeline import PipelineError

from .checks import INFRA_TIMEOUT, check_served_hotel_wifi
from .cluster import HELM_TIMEOUT, Cluster, UpError, command, request, wait_for
from .config import name_for_cluster, read_env, resolve, validate_comparison_profile
from .deploy import Orchestrator, compile_deployment
from .eval_pins import _pin_image, _resolve_revision, resolve_comparison_pins
from .evalhub_discovery import ensure_evalhub_url, register_evalhub_provider
from .judge_discovery import discover_judge
from .release import Release

COMPOSE_URL = "http://127.0.0.1:8080"


def _compose_cmd(tool: str) -> tuple[str, ...]:
    if tool == "podman" and shutil.which("podman-compose"):
        try:
            command("podman", "compose", "version")
            return ("podman", "compose")
        except UpError:
            return ("podman-compose",)
    return (tool, "compose")


def _compose(root: Path, env_file: Path, deployment: bool) -> None:
    tool = os.environ.get("NOKA_CONTAINER_TOOL", "podman")
    if tool not in {"podman", "docker"}:
        raise UpError("Set CONTAINER_TOOL to podman or docker.")
    args = (*_compose_cmd(tool), "-f", str(root / "compose.yml"))
    if env_file.is_file():
        args += ("--env-file", str(env_file))
    if not deployment:
        command(*args, "version")
        return
    command(*args, "up", "--build", "-d", timeout=HELM_TIMEOUT)
    for job in ("bootstrap", "seed"):
        command(*args, "run", "--rm", job, timeout=HELM_TIMEOUT)
    wait_for("local chatbot", _compose_ready, INFRA_TIMEOUT)
    print(f"Chatbot ready: {COMPOSE_URL}", flush=True)


def _compose_ready() -> bool:
    try:
        request(COMPOSE_URL + "/ready")
    except (URLError, TimeoutError):
        return False
    return True


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--env-file", type=Path, default=Path(os.environ.get("NOKA_ENV_FILE", ".env"))
    )
    subcommands = parser.add_subparsers(dest="action", required=True)
    up = subcommands.add_parser("up")
    up.add_argument("--retry-failed", action="store_true")
    subcommands.add_parser("preflight")
    subcommands.add_parser("chat-smoke")
    compile_command = subcommands.add_parser("compile")
    compile_command.add_argument(
        "--output", type=Path, default=Path("artifacts/pipeline-manifest.yaml")
    )
    return parser


def main() -> int:
    args = _parser().parse_args()
    root = Path.cwd()
    try:
        return _run(args, root)
    except (BotoCoreError, ClientError):
        print(
            f"{args.action} failed: the S4 request failed. Check storage access and connectivity.",
            file=sys.stderr,
        )
        return 1
    except (OSError, UpError, PipelineError, ValueError) as error:
        print(f"{args.action} failed: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Interrupted. Run make up to reconcile and resume.", file=sys.stderr)
        return 130


def _smoke(env_file: Path) -> int:
    env = {} if (not env_file.exists() and env_file == Path(".env")) else read_env(env_file)
    if namespace := os.environ.get("NOKA_NAMESPACE_OVERRIDE"):
        env["NAMESPACE"] = namespace
    cluster = Cluster(name_for_cluster(env, "NAMESPACE", 63), env.get("KUBE_CONTEXT", ""))
    check_served_hotel_wifi(cluster, name_for_cluster(env, "HELM_RELEASE", 53))
    return 0


def _attempt(label: str, operation) -> bool:
    """Run one preflight stage, reporting a failure instead of aborting the rest."""
    try:
        operation()
        return True
    except (OSError, UpError, PipelineError, ValueError) as error:
        print(f"{label} failed: {error}", file=sys.stderr)
        return False


def _resolve_pins(config) -> None:
    gate = config.values.get("pipelines", {}).get("gate", {})
    # A create-mode gate resolves its URL from the cluster after this
    # check; its pins are the split-gate set either way.
    if gate.get("url") or gate.get("create"):
        osft = config.values["osft"]
        model = osft.get("baseModel") or config.values["serving"]["modelId"]
        _resolve_revision(osft, "baseRevision", "OSFT_BASE_REVISION", "models", model)
        return
    resolve_comparison_pins(config.values)
    validate_comparison_profile(config.values)


def _preflight(config, cluster: Cluster, root: Path) -> int:
    """Check cluster readiness and comparison pins independently.

    Pins need local binaries and external networks (skopeo, Hugging Face);
    the cluster checks need OpenShift access. Reporting one must not hide
    the other, so each stage runs and reports even when the other fails.
    """
    checks_passed = False
    with TemporaryDirectory(prefix="noka-up-") as workdir:
        release = Release(
            cluster, config.release, root, Path(workdir), extra_args=config.helm_extra_args
        )
        orchestrator = Orchestrator(config, cluster, release, retry_failed=False)
        checks_passed = _attempt("Cluster check", orchestrator.check)
    pins_passed = not config.run_finetune or _attempt(
        "Comparison pin resolution", lambda: _resolve_pins(config)
    )
    if checks_passed and pins_passed:
        print("Preflight passed.")
        return 0
    return 1


def _run(args: argparse.Namespace, root: Path) -> int:
    if args.action == "chat-smoke":
        return _smoke(args.env_file)
    config = resolve(
        root,
        args.env_file,
        namespace_override=os.environ.get("NOKA_NAMESPACE_OVERRIDE"),
        helm_extra_args_override=os.environ.get("NOKA_HELM_EXTRA_ARGS_OVERRIDE"),
        judge_lookup=lambda namespace, context, experiment, judge: discover_judge(
            Cluster(namespace, context), experiment, judge
        ),
    )
    gate = config.values.get("pipelines", {}).get("gate", {})
    # compile and compose are cluster-free: everything below the early
    # returns needs oc, and the EvalHub steps mutate the live cluster.
    if args.action == "compile":
        if gate.get("create") and not gate.get("url"):
            raise UpError(
                "Split-gate compile needs EVAL_HUB_URL. Run make up with "
                "EVAL_HUB_CREATE=true once to create the instance, or set "
                "EVAL_HUB_URL explicitly."
            )
        if config.run_finetune:
            _resolve_pins(config)
        if gate.get("url"):
            for leg, name in (("train", TRAIN_MANIFEST), ("gate", GATE_MANIFEST)):
                output = args.output.with_name(name)
                compiled = compile_deployment(config, output, require_promotion=False, leg=leg)
                print(f"Compiled {compiled.version_name} to {output}")
        else:
            compiled = compile_deployment(config, args.output, require_promotion=False)
            print(f"Compiled {compiled.version_name} to {args.output}")
        return 0
    if config.mode == "compose":
        _compose(root, args.env_file, args.action == "up")
        return 0
    cluster = Cluster(config.namespace, config.context)
    if args.action == "preflight":
        return _preflight(config, cluster, root)
    with TemporaryDirectory(prefix="noka-up-") as workdir:
        release = Release(
            cluster, config.release, root, Path(workdir), extra_args=config.helm_extra_args
        )
        if config.run_finetune and args.action == "up":
            if gate.get("create"):
                # Resolve the URL before the pins so the split-gate branch
                # runs; the provider registration follows once the image is
                # pinned. Pre-applying the chart-rendered EvalHub instance
                # makes helm its owner, so undeploy removes it too.
                ensure_evalhub_url(release, config.values)
            _resolve_pins(config)
            if gate.get("create"):
                register_evalhub_provider(
                    cluster,
                    gate,
                    _pin_image("EVAL_RUNNER_IMAGE", config_from_values(config.values).images.evals),
                    gate.get("namespace") or config.namespace,
                    ca_file=config.kfp_ca_file,
                )
        orchestrator = Orchestrator(
            config, cluster, release, retry_failed=getattr(args, "retry_failed", False)
        )
        outcome = orchestrator.run()
        gate = config.values.get("pipelines", {}).get("gate", {})
        if config.run_finetune and gate.get("url") and gate.get("mode") == "report":
            print(outcome)
        else:
            print(f"Chatbot ready: {outcome}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
