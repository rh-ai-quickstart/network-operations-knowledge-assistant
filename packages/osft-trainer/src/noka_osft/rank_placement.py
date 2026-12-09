"""Assign torchrun rank 0 to a node that can stage the full base model.

mini_trainer's distributed OSFT startup materializes the complete base
model in rank-0 host memory ("Rank 0 loads the full model to CPU")
before the FSDP2 shards are broadcast to the other ranks. JobSet
replicas share one pod spec, so on a mixed pool — e.g. one 58 GiB L40S
node plus 29 GiB A10G nodes — the scheduler can land the operator's
rank-0 pod (``node-0-0``) on a node without the RAM to hold it, and
the run dies to a node OOMKill before the first forward pass.

When ``NOKA_OSFT_RANK0_MIN_NODE_MEMORY_GIB`` is set, every training
pod registers its node's RAM with a tiny TCPStore hosted on the
rendezvous master before training starts. The smallest-indexed node
with enough RAM takes torchrun rank 0 and the remaining pods close the
gap, keeping node ranks dense. Static torchrun hosts rendezvous on
the elected rank-zero pod, so all pods use that pod's address for
torchrun while keeping the original address for the coordination store.

The same store also carries a launch barrier: NCCL's eager bootstrap
connects to rank 0's socket during ``init_process_group`` and gives up
after a bounded number of retries. When rank 0's launcher is still
fetching the multi-GB base model while its peers have already started
torchrun, the peers exhaust their retries against a socket that does
not exist yet and the run dies. Every pod therefore signals
launch-readiness after its model and data are local, and no pod
launches torchrun until the whole fleet has signaled.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import timedelta
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict

if TYPE_CHECKING:
    from torch.distributed import TCPStore

logger = logging.getLogger(__name__)

MIN_NODE_MEMORY_ENV = "NOKA_OSFT_RANK0_MIN_NODE_MEMORY_GIB"
POD_IP_ENV = "NOKA_OSFT_POD_IP"
COORD_PORT_ENV = "NOKA_OSFT_RANK_COORD_PORT"
DEFAULT_COORD_PORT = 29600
COORD_TIMEOUT_ENV = "NOKA_OSFT_RANK_COORD_TIMEOUT_SECONDS"
# Generous by design: a cold node can spend over 15 minutes pulling the
# multi-GB trainer image before its pod runs any code, and the barrier
# must survive that. Better a slow start than a spurious timeout.
DEFAULT_COORD_TIMEOUT_SECONDS = 1800.0
# Kill switch for the launch barrier: set to false/0/off to fall back to
# every pod starting torchrun as soon as its own fetch finishes.
LAUNCH_BARRIER_ENV = "NOKA_OSFT_LAUNCH_BARRIER"
PROC_MEMINFO = Path("/proc/meminfo")
REGISTRATION_PREFIX = "node/"
LAUNCH_READY_PREFIX = "launch-ready/"
# The master pod pins its server store for the process lifetime; see
# exchange_node_memory. Every pod records the server address so later
# coordination (the launch barrier) can open its own client connection.
_COORDINATION_STORE: TCPStore | None = None
_COORD_SERVER: tuple[str, int] | None = None


class RankPlacementError(RuntimeError):
    """Rank-0 placement coordination failed."""


class NodeRegistration(TypedDict):
    mem_gib: float
    pod_ip: str


def plan_node_ranks(memory_gib: dict[int, float], threshold_gib: float) -> dict[int, int]:
    """Dense node-rank map that puts a RAM-rich node at rank 0.

    The smallest node index meeting the threshold becomes rank 0; every
    other index keeps its relative order in the remaining ranks, so the
    values are exactly ``range(len(memory_gib))``.
    """
    eligible = sorted(index for index, memory in memory_gib.items() if memory >= threshold_gib)
    if not eligible:
        registrations = ", ".join(
            f"node/{index}={memory:.1f}GiB" for index, memory in sorted(memory_gib.items())
        )
        raise RankPlacementError(
            f"no training node has at least {threshold_gib} GiB RAM for rank-0 model "
            f"staging ({registrations}) — schedule the run on nodes with more memory "
            f"or lower {MIN_NODE_MEMORY_ENV}"
        )
    rank_zero = eligible[0]
    return {
        index: 0 if index == rank_zero else (index + 1 if index < rank_zero else index)
        for index in memory_gib
    }


def node_memory_gib(meminfo_path: Path = PROC_MEMINFO) -> float:
    """Total RAM of the node this pod landed on, in GiB."""
    try:
        lines = meminfo_path.read_text(encoding="ascii").splitlines()
    except OSError as error:
        raise RankPlacementError(f"cannot read {meminfo_path}: {error}") from None
    for line in lines:
        if line.startswith("MemTotal:"):
            kib = int(line.split()[1])
            return kib / 1024 / 1024
    raise RankPlacementError(f"cannot read MemTotal from {meminfo_path}")


def exchange_node_memory(
    my_index: int,
    nnodes: int,
    host: str,
    port: int,
    timeout_seconds: float,
    memory_gib: float,
) -> dict[int, NodeRegistration]:
    """Register this pod's node RAM and return every pod's registration.

    The pod the operator ranked 0 hosts the coordination store at the
    same rendezvous master address torchrun itself will use (on a
    separate port); every pod — including the host — publishes one
    ``node/<index>`` key and blocks until all ``nnodes`` keys exist, so
    a pod that never schedules fails the run loudly here instead of
    hanging the rendezvous later.

    The master's store is pinned in a module global: when the rank-0
    launcher's exchange returns, its TCPStore would otherwise be
    garbage-collected and the server socket closed while slower pods
    are still in ``multi_get`` — they die to a connection reset and
    crash-loop against a store that will never come back. Pinning keeps
    the server up for the pod's lifetime (one idle listening socket, no
    conflict with torchrun's rendezvous on the master port). Client
    pods pin nothing — they need no store after this call — but every
    pod records the server address for later coordination.
    """
    from torch.distributed import TCPStore

    global _COORDINATION_STORE, _COORD_SERVER
    timeout = timedelta(seconds=timeout_seconds)
    store = TCPStore(
        host,
        port,
        world_size=nnodes,
        is_master=my_index == 0,
        wait_for_workers=False,
        timeout=timeout,
    )
    if my_index == 0:
        _COORDINATION_STORE = store
    _COORD_SERVER = (host, port)
    store.set(
        f"{REGISTRATION_PREFIX}{my_index}",
        json.dumps({"mem_gib": memory_gib, "pod_ip": os.environ.get(POD_IP_ENV, "")}),
    )
    keys = [f"{REGISTRATION_PREFIX}{index}" for index in range(nnodes)]
    store.wait(keys, timeout)
    return {index: json.loads(payload) for index, payload in enumerate(store.multi_get(keys))}


def reassign_node_rank() -> int:
    """Move torchrun rank 0 onto a node that can stage the full model.

    Returns this pod's node rank (unchanged when the feature is off or
    the run is single-node) and rewrites ``PET_NODE_RANK`` in place so
    Training Hub's ``get_torchrun_params`` launches torchrun with the
    planned rank.
    """
    threshold = os.environ.get(MIN_NODE_MEMORY_ENV)
    my_index = int(os.environ.get("PET_NODE_RANK", "0"))
    nnodes = int(os.environ.get("PET_NNODES", "1"))
    if not threshold or nnodes <= 1:
        return my_index
    host = os.environ.get("PET_MASTER_ADDR") or os.environ.get("MASTER_ADDR")
    if not host:
        raise RankPlacementError(
            f"{MIN_NODE_MEMORY_ENV} is set but PET_MASTER_ADDR is absent — "
            "rank placement needs the trainer operator's rendezvous address"
        )
    threshold_gib = float(threshold)
    port = int(os.environ.get(COORD_PORT_ENV, DEFAULT_COORD_PORT))
    timeout_seconds = float(os.environ.get(COORD_TIMEOUT_ENV, DEFAULT_COORD_TIMEOUT_SECONDS))
    memory_gib = node_memory_gib()
    registrations = exchange_node_memory(my_index, nnodes, host, port, timeout_seconds, memory_gib)
    memory_by_index = {index: node["mem_gib"] for index, node in registrations.items()}
    ranks = plan_node_ranks(memory_by_index, threshold_gib)
    _apply_rank_plan(my_index, ranks, registrations)
    return ranks[my_index]


def _apply_rank_plan(
    my_index: int, ranks: dict[int, int], registrations: dict[int, NodeRegistration]
) -> None:
    elected_index = next(index for index, rank in ranks.items() if rank == 0)
    if elected_index != 0:
        elected_ip = registrations[elected_index]["pod_ip"]
        if not elected_ip:
            raise RankPlacementError(f"elected rank-zero pod is missing {POD_IP_ENV}")
        os.environ["PET_MASTER_ADDR"] = elected_ip
        os.environ["MASTER_ADDR"] = elected_ip
    for index, node in sorted(registrations.items()):
        logger.info(
            "rank placement: node/%d (%.1f GiB RAM) -> torchrun rank %d",
            index,
            node["mem_gib"],
            ranks[index],
        )
    planned = ranks[my_index]
    if planned != my_index:
        logger.info(
            "rank placement: moving this pod from torchrun rank %d to %d so rank 0 "
            "stages the model on a node with enough RAM",
            my_index,
            planned,
        )
        os.environ["PET_NODE_RANK"] = str(planned)


def coordinate_training_launch() -> None:
    """Hold every pod at the torchrun launch until the fleet is ready.

    Call after the base model and training data are local, right before
    training starts. NCCL's eager bootstrap connects to rank 0's socket
    during ``init_process_group`` and gives up after a bounded number
    of retries — a peer that starts torchrun minutes before rank 0
    finishes its model fetch dies to a connection refused and the run
    wedges (the surviving ranks block in the shard broadcast forever).
    Every pod registers a launch-ready key and blocks until all exist,
    so torchrun starts across the fleet within seconds of the slowest
    pod's fetch.

    A no-op when the election did not run (feature off or single node)
    or ``NOKA_OSFT_LAUNCH_BARRIER`` disables the barrier. A pod that
    never signals fails its peers loudly here after the coordination
    timeout instead of hanging the rendezvous later.
    """
    if _COORD_SERVER is None:
        return
    nnodes = int(os.environ.get("PET_NNODES", "1"))
    if nnodes <= 1 or not _launch_barrier_enabled():
        return
    timeout_seconds = float(os.environ.get(COORD_TIMEOUT_ENV, DEFAULT_COORD_TIMEOUT_SECONDS))
    # The master reuses its pinned server store; every other pod opens a
    # fresh client connection to the coordination server.
    store = _COORDINATION_STORE
    if store is None:
        from torch.distributed import TCPStore

        host, port = _COORD_SERVER
        store = TCPStore(host, port, is_master=False, timeout=timedelta(seconds=timeout_seconds))
    # PET_NODE_RANK was rewritten to the planned torchrun rank, which is
    # dense over range(nnodes) — the launch-ready key set is complete
    # whichever numbering it uses.
    my_rank = int(os.environ.get("PET_NODE_RANK", "0"))
    keys = [f"{LAUNCH_READY_PREFIX}{rank}" for rank in range(nnodes)]
    store.set(f"{LAUNCH_READY_PREFIX}{my_rank}", "1")
    store.wait(keys, timedelta(seconds=timeout_seconds))
    logger.info("launch barrier: all %d training pods ready — starting torchrun together", nnodes)


def _launch_barrier_enabled() -> bool:
    value = os.environ.get(LAUNCH_BARRIER_ENV, "").strip().lower()
    return value not in {"0", "false", "no", "off"}
