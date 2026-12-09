"""Rank-0 placement: dense remapping plus a live multi-pod TCPStore exchange."""

import os
import socket
import threading
import time
from datetime import timedelta

import pytest
from noka_osft import rank_placement
from noka_osft.rank_placement import (
    MIN_NODE_MEMORY_ENV,
    RankPlacementError,
    coordinate_training_launch,
    exchange_node_memory,
    node_memory_gib,
    plan_node_ranks,
    reassign_node_rank,
)


@pytest.fixture(autouse=True)
def _fresh_coordination_store():
    """Start each test without coordination state; drop it afterwards too."""
    rank_placement._COORDINATION_STORE = None
    rank_placement._COORD_SERVER = None
    yield
    rank_placement._COORDINATION_STORE = None
    rank_placement._COORD_SERVER = None


def free_port() -> int:
    pytest.importorskip("torch.distributed")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


class TestPlanNodeRanks:
    def test_identity_when_rank_zero_already_big(self):
        assert plan_node_ranks({0: 57.8, 1: 28.9, 2: 28.9}, 45) == {0: 0, 1: 1, 2: 2}

    def test_big_node_at_middle_index_takes_rank_zero(self):
        assert plan_node_ranks({0: 28.9, 1: 57.8, 2: 28.9}, 45) == {0: 1, 1: 0, 2: 2}

    def test_big_node_at_last_index_takes_rank_zero(self):
        assert plan_node_ranks({0: 28.9, 1: 28.9, 2: 57.8}, 45) == {0: 1, 1: 2, 2: 0}

    def test_ranks_stay_dense(self):
        for big_index in range(4):
            memory = {index: 57.8 if index == big_index else 28.9 for index in range(4)}
            assert sorted(plan_node_ranks(memory, 45).values()) == list(range(4))

    def test_lowest_eligible_index_wins_when_several_qualify(self):
        memory = {0: 28.9, 1: 57.8, 2: 57.8}
        assert plan_node_ranks(memory, 45) == {0: 1, 1: 0, 2: 2}

    def test_no_eligible_node_raises_with_registrations(self):
        with pytest.raises(RankPlacementError, match=r"node/0=28.9GiB"):
            plan_node_ranks({0: 28.9, 1: 29.1}, 45)


class TestNodeMemory:
    def test_reads_memtotal_kib(self, tmp_path):
        meminfo = tmp_path / "meminfo"
        meminfo.write_text(
            "MemFree:  100 kB\nMemTotal:  60651616 kB\nSwapTotal: 0 kB\n",
            encoding="ascii",
        )
        assert node_memory_gib(meminfo) == pytest.approx(57.84, abs=0.01)

    def test_missing_memtotal_raises(self, tmp_path):
        with pytest.raises(RankPlacementError, match="cannot read"):
            node_memory_gib(tmp_path / "absent")

    def test_meminfo_without_memtotal_raises(self, tmp_path):
        meminfo = tmp_path / "meminfo"
        meminfo.write_text("MemFree: 100 kB\n", encoding="ascii")
        with pytest.raises(RankPlacementError, match="MemTotal"):
            node_memory_gib(meminfo)


class TestExchangeNodeMemory:
    def test_all_pods_see_every_registration(self):
        """Server (rank-0 pod) and clients exchange over a real TCPStore.

        The pods run concurrently (threads stand in for processes): each
        registers then blocks on the barrier until all three keys exist,
        so a sequential loop would deadlock on the first pod's wait.
        """
        port = free_port()
        memories = (57.8, 28.9, 28.9)
        results: dict[int, dict[int, rank_placement.NodeRegistration]] = {}
        threads = [
            threading.Thread(
                target=lambda index=index: results.setdefault(
                    index, exchange_node_memory(index, 3, "127.0.0.1", port, 30.0, memories[index])
                ),
            )
            for index in range(3)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=60)
        assert not any(thread.is_alive() for thread in threads), "exchange barrier deadlocked"
        expected = {
            index: {"mem_gib": memory, "pod_ip": os.environ.get(rank_placement.POD_IP_ENV, "")}
            for index, memory in enumerate(memories)
        }
        assert results == {index: expected for index in range(3)}

    def test_server_stays_reachable_after_the_host_pod_proceeds(self):
        """The rank-0 launcher must not tear the store down behind the others.

        Regression: the store used to be garbage-collected when the
        host's exchange returned, closing the server socket while slower
        pods were still reading keys — they crashed to a connection
        reset and then crash-looped against a store that never came
        back. A fresh client must still be able to connect and read the
        registrations after the host has moved on to model download.
        """
        port = free_port()
        late_peer = threading.Thread(
            target=lambda: exchange_node_memory(1, 2, "127.0.0.1", port, 30.0, 28.9)
        )
        late_peer.start()
        exchange_node_memory(0, 2, "127.0.0.1", port, 30.0, 57.8)
        late_peer.join(timeout=30)
        assert not late_peer.is_alive(), "late peer could not finish its exchange"
        from torch.distributed import TCPStore

        late_reader = TCPStore("127.0.0.1", port, is_master=False, timeout=timedelta(seconds=10))
        assert late_reader.get("node/0")


class TestReassignNodeRank:
    def env(self, monkeypatch, **overrides):
        values = {
            "PET_NODE_RANK": "1",
            "PET_NNODES": "3",
            "PET_MASTER_ADDR": "127.0.0.1",
            MIN_NODE_MEMORY_ENV: "45",
        }
        values.update(overrides)
        for name, value in values.items():
            monkeypatch.setenv(name, value)

    def test_feature_off_is_a_noop(self, monkeypatch):
        monkeypatch.setenv("PET_NODE_RANK", "2")
        monkeypatch.delenv(MIN_NODE_MEMORY_ENV, raising=False)
        assert reassign_node_rank() == 2

    def test_single_node_is_a_noop(self, monkeypatch):
        self.env(monkeypatch, PET_NNODES="1")
        assert reassign_node_rank() == 1

    def test_moves_rank_onto_the_big_node(self, monkeypatch, tmp_path):
        port = free_port()
        elected_ip = "127.0.0.2"
        monkeypatch.setenv(rank_placement.POD_IP_ENV, elected_ip)
        monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
        self.env(monkeypatch, PET_NODE_RANK="1", PET_MASTER_ADDR="127.0.0.1")
        monkeypatch.setattr("noka_osft.rank_placement.node_memory_gib", lambda: 57.8)

        # Simulate the other pods on the same store: small nodes (28.9 GiB)
        # at indices 0 and 2 run concurrently with this pod (57.8 GiB,
        # index 1), which calls the real reassign path on the main thread.
        peers = [
            threading.Thread(
                target=lambda index=index: exchange_node_memory(
                    index, 3, "127.0.0.1", port, 30.0, 28.9
                )
            )
            for index in (0, 2)
        ]
        for peer in peers:
            peer.start()
        monkeypatch.setenv("NOKA_OSFT_RANK_COORD_PORT", str(port))
        try:
            assert reassign_node_rank() == 0
        finally:
            for peer in peers:
                peer.join(timeout=30)
        assert not any(peer.is_alive() for peer in peers)
        assert os.environ["PET_NODE_RANK"] == "0"
        assert os.environ["PET_MASTER_ADDR"] == elected_ip
        assert os.environ["MASTER_ADDR"] == elected_ip
        assert rank_placement._COORD_SERVER == ("127.0.0.1", port)

    def test_missing_master_addr_raises(self, monkeypatch):
        self.env(monkeypatch, PET_MASTER_ADDR="")
        monkeypatch.delenv("MASTER_ADDR", raising=False)
        monkeypatch.setattr("noka_osft.rank_placement.node_memory_gib", lambda: 57.8)
        with pytest.raises(RankPlacementError, match="PET_MASTER_ADDR"):
            reassign_node_rank()


class TestCoordinateTrainingLaunch:
    def env(self, monkeypatch, port: int, **overrides):
        values = {
            "PET_NODE_RANK": "0",
            "PET_NNODES": "2",
            "PET_MASTER_ADDR": "127.0.0.1",
            MIN_NODE_MEMORY_ENV: "45",
            "NOKA_OSFT_RANK_COORD_PORT": str(port),
        }
        values.update(overrides)
        for name, value in values.items():
            monkeypatch.setenv(name, value)

    def test_without_a_store_it_is_a_noop(self, monkeypatch):
        # Feature off or single node: no election ran, nothing is pinned.
        monkeypatch.delenv(MIN_NODE_MEMORY_ENV, raising=False)
        monkeypatch.setenv("PET_NNODES", "3")
        coordinate_training_launch()

    def test_single_node_is_a_noop(self, monkeypatch):
        self.env(monkeypatch, free_port(), PET_NNODES="1")
        monkeypatch.setattr("noka_osft.rank_placement.node_memory_gib", lambda: 57.8)
        assert reassign_node_rank() == 0
        coordinate_training_launch()

    def test_barrier_holds_until_the_last_pod_signals(self, monkeypatch):
        """A pod must not launch torchrun before its slowest peer is ready.

        Regression: peers that start NCCL bootstrap while rank 0 is still
        fetching the base model exhaust NCCL connect retries against a
        socket that does not exist yet, and the run wedges.
        """
        port = free_port()
        self.env(monkeypatch, port, PET_NODE_RANK="0", PET_NNODES="2")
        monkeypatch.setattr("noka_osft.rank_placement.node_memory_gib", lambda: 57.8)
        peer = threading.Thread(
            target=lambda: exchange_node_memory(1, 2, "127.0.0.1", port, 30.0, 28.9)
        )
        peer.start()
        assert reassign_node_rank() == 0  # pins the coordination store
        peer.join(timeout=30)
        assert not peer.is_alive()

        # The peer pod finishes its model fetch a second late and only
        # then signals launch-ready, from its own store client.
        from torch.distributed import TCPStore

        def late_peer_signal():
            time.sleep(1.0)
            client = TCPStore("127.0.0.1", port, is_master=False, timeout=timedelta(seconds=10))
            client.set("launch-ready/1", "1")

        late_peer = threading.Thread(target=late_peer_signal)
        late_peer.start()
        started = time.monotonic()
        coordinate_training_launch()
        held_for = time.monotonic() - started
        late_peer.join(timeout=10)
        assert not late_peer.is_alive()
        assert held_for >= 0.5, "launch barrier returned before every pod signaled"

    def test_barrier_can_be_disabled_without_a_rebuild(self, monkeypatch):
        """The kill switch restores per-pod launches for live debugging."""
        port = free_port()
        self.env(monkeypatch, port, PET_NODE_RANK="0", PET_NNODES="2")
        monkeypatch.setattr("noka_osft.rank_placement.node_memory_gib", lambda: 57.8)
        peer = threading.Thread(
            target=lambda: exchange_node_memory(1, 2, "127.0.0.1", port, 30.0, 28.9)
        )
        peer.start()
        assert reassign_node_rank() == 0
        peer.join(timeout=30)
        monkeypatch.setenv("NOKA_OSFT_LAUNCH_BARRIER", "false")
        # No peer ever signals launch-ready: the barrier must not wait.
        coordinate_training_launch()

    def test_client_pod_opens_its_own_barrier_connection(self, monkeypatch):
        """Non-master pods coordinate over a fresh client, not the master's store."""
        port = free_port()
        self.env(monkeypatch, port, PET_NODE_RANK="1", PET_NNODES="2")
        monkeypatch.setattr("noka_osft.rank_placement.node_memory_gib", lambda: 28.9)

        # The master pod (index 0) registers from its own thread.
        master = threading.Thread(
            target=lambda: exchange_node_memory(0, 2, "127.0.0.1", port, 30.0, 57.8)
        )
        master.start()
        # This pod is index 1 on the main thread: the 57.8 GiB node at
        # index 0 takes rank 0, so this pod keeps rank 1 — and its
        # reassign must NOT clobber the master's pinned server store.
        assert reassign_node_rank() == 1
        master.join(timeout=30)
        assert not master.is_alive()
        assert rank_placement._COORD_SERVER == ("127.0.0.1", port)
        # The client's reassign must not have torn down the master's
        # pinned server: a fresh client can still reach it.
        from torch.distributed import TCPStore

        probe = TCPStore("127.0.0.1", port, is_master=False, timeout=timedelta(seconds=10))
        assert probe.get("node/0")

        def late_master_signal():
            time.sleep(1.0)
            client = TCPStore("127.0.0.1", port, is_master=False, timeout=timedelta(seconds=10))
            client.set("launch-ready/0", "1")

        late_master = threading.Thread(target=late_master_signal)
        late_master.start()
        started = time.monotonic()
        coordinate_training_launch()
        held_for = time.monotonic() - started
        late_master.join(timeout=10)
        assert not late_master.is_alive()
        assert held_for >= 0.5, "client barrier returned before the master signaled"
