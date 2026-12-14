"""Bounded OpenShift and Helm operations for the operator CLI."""

import json
import re
import selectors
import subprocess
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from urllib.error import URLError
from urllib.request import Request, urlopen

API_TIMEOUT = 30
HELM_TIMEOUT = 15 * 60
POLL_SECONDS = 5
# Failures that mean the request never reached the API server (name
# resolution and connection establishment), so retrying cannot duplicate a
# write. Observed on hosts with a flaky resolver as
# ``server misbehaving`` / helm's ``cluster unreachable``.
TRANSIENT_COMMAND_ERROR = re.compile(
    r"cluster unreachable|server misbehaving|no such host|connection refused"
)
COMMAND_ATTEMPTS = 3
COMMAND_RETRY_SECONDS = 5
PORT_FORWARD_ADDRESS = re.compile(r"Forwarding from 127\.0\.0\.1:(\d+) ->")


class UpError(Exception):
    """An actionable deployment error."""

    # Raw command stderr when the user-facing message hides it (payload
    # commands redact their echo because it may contain Secret data).
    detail: str = ""


def command(*args: str, payload: str | None = None, timeout: int = API_TIMEOUT) -> str:
    try:
        completed = subprocess.run(
            args, input=payload, capture_output=True, text=True, timeout=timeout, check=True
        )
    except FileNotFoundError as error:
        raise UpError(f"Install {args[0]} and add it to PATH.") from error
    except subprocess.TimeoutExpired as error:
        raise UpError(f"{args[0]} timed out after {timeout}s.") from error
    except subprocess.CalledProcessError as error:
        # An API error may echo a rejected manifest, including Secret data:
        # payload commands hide the echo from the message but keep it on
        # .detail for callers that know their manifest is safe to name.
        detail = error.stderr.strip()
        message = (
            f"{args[0]} failed: {detail}"
            if payload is None
            else f"{args[0]} failed: request rejected"
        )
        failure = UpError(message)
        failure.detail = detail
        raise failure from error
    return completed.stdout


def command_with_retry(*args: str, payload: str | None = None, timeout: int = API_TIMEOUT) -> str:
    """``command`` that rides out transient connection failures.

    Only failures proving the request never reached the API server are
    retried, so a write cannot be applied twice. Payload commands lose
    their error detail (secrets) and are never retried here.
    """
    for attempt in range(1, COMMAND_ATTEMPTS + 1):
        try:
            return command(*args, payload=payload, timeout=timeout)
        except UpError as error:
            if (
                attempt == COMMAND_ATTEMPTS
                or payload
                or not TRANSIENT_COMMAND_ERROR.search(str(error))
            ):
                raise
            time.sleep(COMMAND_RETRY_SECONDS)
    raise AssertionError("unreachable")


def wait_for(label: str, probe: Callable[[], object], seconds: int) -> object:
    print(f"Waiting for {label}", flush=True)
    deadline = time.monotonic() + seconds
    while True:
        if matched := probe():
            return matched
        if time.monotonic() >= deadline:
            raise UpError(f"Timed out waiting for {label} after {seconds}s.")
        time.sleep(POLL_SECONDS)


def request(url: str, body: dict | None = None, timeout: int = API_TIMEOUT) -> bytes:
    payload = json.dumps(body).encode() if body is not None else None
    with urlopen(
        Request(url, data=payload, headers={"Content-Type": "application/json"}), timeout=timeout
    ) as response:
        return response.read()


class Cluster:
    def __init__(self, namespace: str, context: str = ""):
        self.namespace = namespace
        self.context = context or command("oc", "config", "current-context").strip()
        self.check_write: Callable[[], None] = lambda: None

    def oc(self, *args: str, payload: str | None = None, timeout: int = API_TIMEOUT) -> str:
        return command_with_retry(
            "oc",
            "--context",
            self.context,
            "-n",
            self.namespace,
            *args,
            payload=payload,
            timeout=timeout,
        )

    def helm(self, *args: str, write: bool = False) -> str:
        if write:
            self.check_write()
        return command_with_retry(
            "helm",
            "--kube-context",
            self.context,
            "-n",
            self.namespace,
            *args,
            timeout=HELM_TIMEOUT,
        )

    def get(self, kind: str, name: str = "", *flags: str) -> dict:
        names = (name,) if name else ()
        output = self.oc("get", kind, *names, *flags, "-o", "json", "--ignore-not-found")
        return json.loads(output) if output.strip() else {}

    def apply(self, manifest: dict, *, force: bool = False) -> None:
        self.check_write()
        try:
            self.oc(
                "apply",
                "--server-side",
                "--field-manager=noka-up",
                *(("--force-conflicts",) if force else ()),
                "-f",
                "-",
                payload=json.dumps(manifest),
            )
        except UpError as error:
            if manifest.get("kind") == "Secret" or not error.detail:
                raise
            # Non-secret manifests are safe to name: surface the API's
            # own conflict or validation message instead of a bare
            # "request rejected" that hides the fix.
            raise UpError(f"oc apply failed: {error.detail}") from error

    def delete(self, kind: str, name: str) -> None:
        self.check_write()
        self.oc("delete", kind, name, "--ignore-not-found", "--wait=false")

    def allowed(self, verb: str, resource: str) -> bool:
        kind, _, subresource = resource.partition("/")
        flags = ("--subresource", subresource) if subresource else ()
        try:
            return self.oc("auth", "can-i", verb, kind, *flags).strip() == "yes"
        except UpError:
            return False

    @contextmanager
    def forward(self, target: str, port: int) -> Iterator[str]:
        args = ("oc", "--context", self.context, "-n", self.namespace, "port-forward")
        with subprocess.Popen(
            (*args, "--address", "127.0.0.1", target, f":{port}"),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        ) as process:
            try:
                yield _forward_url(process, target)
            finally:
                process.terminate()
                try:
                    process.wait(timeout=API_TIMEOUT)
                except subprocess.TimeoutExpired:
                    process.kill()


def _forward_url(process: subprocess.Popen, target: str) -> str:
    deadline = time.monotonic() + API_TIMEOUT
    with selectors.DefaultSelector() as selector:
        selector.register(process.stdout, selectors.EVENT_READ)
        while process.poll() is None and (remaining := deadline - time.monotonic()) > 0:
            if selector.select(remaining) and (line := process.stdout.readline()):
                if matched := PORT_FORWARD_ADDRESS.search(line):
                    return f"http://127.0.0.1:{matched[1]}"
    raise UpError(f"Could not open a port-forward to {target}.")


def healthy(cluster: Cluster, service: str, port: int, path: str) -> bool:
    try:
        with cluster.forward(f"service/{service}", port) as endpoint:
            request(endpoint + path)
    except (UpError, URLError, ConnectionError, TimeoutError):
        return False
    return True
