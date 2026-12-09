"""Compare the stock and chunked checkpoint loads on two CPU ranks."""

import os
from datetime import timedelta
from types import SimpleNamespace

import pytest
from noka_osft import worker

WORLD_SIZE = 2
TENSOR_LENGTH = 8
CHUNK_BYTES = TENSOR_LENGTH * 4
GIB_BYTES = 1024**3


def _sharded_model(mesh):
    import torch
    from torch.distributed.tensor import Shard, distribute_tensor
    from torch.nn import Module, Parameter

    model = Module()
    model.orig_param_registry = {}
    for name, role in (("first", "ordinary"), ("second", "ordinary"), ("adapter", "osft_target")):
        model.register_parameter(
            name, Parameter(distribute_tensor(torch.zeros(TENSOR_LENGTH), mesh, [Shard(0)]))
        )
        model.orig_param_registry[name] = SimpleNamespace(role=role)
    return model


def _compare_state_loads(rank, rendezvous):
    import torch
    from mini_trainer import osft_utils
    from torch import distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.nn import Module

    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=WORLD_SIZE,
        timeout=timedelta(seconds=30),
    )
    try:
        mesh = init_device_mesh("cpu", (WORLD_SIZE,))
        stock_model = _sharded_model(mesh)
        chunked_model = _sharded_model(mesh)
        weights = {
            "first": torch.arange(TENSOR_LENGTH, dtype=torch.float32),
            "second": torch.arange(TENSOR_LENGTH, dtype=torch.float32) + TENSOR_LENGTH,
            "adapter": torch.ones(TENSOR_LENGTH),
        }
        source = weights if rank == 0 else {}
        stock_class = osft_utils.create_osft_model_class(Module)
        stock_class.post_fsdp2_wrap_synchronize_state_dict_across_procs(stock_model, source.copy())
        os.environ[worker.SYNC_CHUNK_GIB_ENV] = str(CHUNK_BYTES / GIB_BYTES)
        worker._install_chunked_state_sync()
        chunked_class = osft_utils.create_osft_model_class(Module)
        chunked_class.post_fsdp2_wrap_synchronize_state_dict_across_procs(
            chunked_model, source.copy()
        )
        _assert_weights_match(stock_model, chunked_model, weights, rank)
    finally:
        dist.destroy_process_group()


def _assert_weights_match(stock_model, chunked_model, weights, rank):
    import torch

    for name, parameter in chunked_model.named_parameters():
        local_shard = parameter.to_local()
        stock_shard = stock_model.get_parameter(name).to_local()
        expected = weights[name].chunk(WORLD_SIZE)[rank]
        if name == "adapter":
            expected = torch.zeros_like(expected)
        torch.testing.assert_close(local_shard, stock_shard)
        torch.testing.assert_close(local_shard, expected)


def test_chunked_broadcast_matches_stock_on_every_rank(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("mini_trainer.osft_utils")
    from torch.multiprocessing import spawn

    spawn(
        _compare_state_loads,
        args=((tmp_path / "rendezvous").as_uri(),),
        nprocs=WORLD_SIZE,
    )
