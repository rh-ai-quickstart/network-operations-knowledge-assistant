"""Keep Mini Trainer 0.9.0's lazy FSDP2 loading in the requested dtype."""

import logging
import os
import runpy
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from functools import wraps
from pathlib import Path

logger = logging.getLogger(__name__)


@contextmanager
def training_worker() -> Iterator[None]:
    # torch/distributed/run.py config_from_args uses PYTHON_EXEC for its workers.
    previous = os.environ.get("PYTHON_EXEC")
    os.environ["PYTHON_EXEC"] = str(Path(sys.executable).with_name("noka-osft-worker"))
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("PYTHON_EXEC", None)
        else:
            os.environ["PYTHON_EXEC"] = previous


OSFT_FACTOR_SUBMODULE = ".osft_params."


def _freeze_non_targets(model) -> None:
    """Reduce GPT-OSS training memory by freezing non-SVD parameters.

    Mini Trainer's GPT-OSS OSFT config applies the SVD low-rank subspace
    only to the attention projections; every other parameter — the ~19B
    MoE expert weights — would otherwise take regular AdamW updates
    (gradients plus fp32 moments ≈ 250 GB across ranks for gpt-oss-20b,
    beyond a single 48 GB card even for the first forward pass in BF16).

    In the lazy-init path the decomposition runs during ``from_pretrained``
    (before ``freeze_router_params``), so the trainable ``U_low``/``S_low``/
    ``V_low`` factors are already registered as the ``osft_params``
    submodule when this runs. Freezing every remaining parameter except
    those factors leaves the adapters as the only trainable parameters,
    so the optimizer only ever sees them.
    """
    frozen = 0
    for name, parameter in model.named_parameters():
        if parameter.requires_grad and OSFT_FACTOR_SUBMODULE not in name:
            parameter.requires_grad = False
            frozen += 1
    logger.info(
        "OSFT freeze-non-targets: froze %d non-target parameters; "
        "training only the SVD attention adapters",
        frozen,
    )


def _install_freeze_non_targets() -> None:
    """Patch Mini Trainer's router freeze into a full non-target freeze.

    ``setup_model_for_training`` calls ``freeze_router_params(model)``
    after loading a GPT-OSS model and before building the optimizer, so
    widening exactly that call freezes the experts in time for optimizer
    construction. The freeze is opt-in via NOKA_OSFT_FREEZE_NON_TARGETS=1
    and only widens the GPT-OSS branch — non-GPT-OSS models keep the
    stock behavior.
    """
    import mini_trainer.gpt_oss_utils as gpt_oss_utils
    import mini_trainer.setup_model_for_training as setup_module

    stock_freeze = setup_module.freeze_router_params

    @wraps(stock_freeze)
    def freeze_routers_and_non_targets(model) -> bool:
        applied = stock_freeze(model)
        if not applied:
            return False
        if os.environ.get("NOKA_OSFT_FREEZE_NON_TARGETS") == "1":
            _freeze_non_targets(model)
        return True

    setup_module.freeze_router_params = freeze_routers_and_non_targets
    gpt_oss_utils.freeze_router_params = freeze_routers_and_non_targets


def _chunk_keys_by_bytes(state_dict: dict, chunk_bytes: int) -> list[list[str]]:
    """Split state-dict keys into chunks of bounded total tensor bytes."""
    chunks: list[list[str]] = []
    current: list[str] = []
    current_bytes = 0
    for key, tensor in state_dict.items():
        tensor_bytes = tensor.numel() * tensor.element_size()
        if current and current_bytes + tensor_bytes > chunk_bytes:
            chunks.append(current)
            current, current_bytes = [], 0
        current.append(key)
        current_bytes += tensor_bytes
    if current:
        chunks.append(current)
    return chunks


SYNC_CHUNK_GIB_ENV = "NOKA_OSFT_SYNC_CHUNK_GIB"


def _install_chunked_state_sync() -> None:
    """Patch Mini Trainer's one-shot FSDP2 state broadcast into chunks.

    ``post_fsdp2_wrap_synchronize_state_dict_across_procs`` broadcasts
    the entire non-OSFT state dict in a single ``set_model_state_dict``
    call: every receiving rank materializes the full broadcast on the
    GPU next to its FSDP2 shards (gpt-oss-20b: ~12 GiB shard plus up to
    ~36 GiB of incoming broadcast on a 22 GiB A10G — CUDA OOM
    mid-broadcast, wedging the run). Splitting the broadcast into
    bounded chunks caps the receiver's transient at one chunk.

    Receivers hold no tensors, so rank 0 broadcasts the chunk key
    boundaries once and everyone loads chunk by chunk, freeing each
    before the next. Opt-in via ``NOKA_OSFT_SYNC_CHUNK_GIB`` (e.g.
    "2"); unset keeps the stock one-shot broadcast.
    """
    chunk_gib = os.environ.get(SYNC_CHUNK_GIB_ENV, "").strip()
    if not chunk_gib:
        return
    chunk_bytes = int(float(chunk_gib) * 1024**3)

    import mini_trainer.osft_utils as osft_utils
    import mini_trainer.setup_model_for_training as setup_module

    def chunked_sync(dist_model, og_state_dict):
        import torch
        import torch.distributed as dist
        from torch.distributed.checkpoint.state_dict import (
            StateDictOptions,
            set_model_state_dict,
        )

        non_osft_sd = {}
        if dist.get_rank() == 0:
            for key, spec in dist_model.orig_param_registry.items():
                if spec.role == "osft_target":
                    continue
                non_osft_sd[key] = og_state_dict.pop(key)
        chunk_keys = _chunk_keys_by_bytes(non_osft_sd, chunk_bytes)

        # Receivers have no tensors: rank 0 shares the boundaries so
        # every rank makes the same sequence of partial loads.
        boundaries = [chunk_keys if dist.get_rank() == 0 else None]
        dist.broadcast_object_list(boundaries, src=0)
        chunk_keys = boundaries[0]

        options = StateDictOptions(broadcast_from_rank0=True, strict=False, full_state_dict=True)
        for index, keys in enumerate(chunk_keys):
            chunk = {key: non_osft_sd[key] for key in keys} if dist.get_rank() == 0 else {}
            set_model_state_dict(model=dist_model, model_state_dict=chunk, options=options)
            if dist.get_rank() == 0:
                logger.info(
                    "chunked state sync: chunk %d/%d (%d tensors)",
                    index + 1,
                    len(chunk_keys),
                    len(keys),
                )
            chunk.clear()
            del chunk
            torch.cuda.empty_cache()

    # ModelWithOSFT is built per run by create_osft_model_class, and
    # setup_model_for_training imported the factory by value — patch
    # every live reference (same pattern as the freeze patch).
    stock_factory = osft_utils.create_osft_model_class

    @wraps(stock_factory)
    def factory_with_chunked_sync(base_cls):
        model_cls = stock_factory(base_cls)
        model_cls.post_fsdp2_wrap_synchronize_state_dict_across_procs = staticmethod(chunked_sync)
        return model_cls

    osft_utils.create_osft_model_class = factory_with_chunked_sync
    setup_module.create_osft_model_class = factory_with_chunked_sync


def _align_initial_state(model, dtype) -> None:
    # mini_trainer/osft_utils.py compute_distributed_svd uses the dtype
    # recorded by the meta model, which can differ from the training dtype.
    for name, parameter in model.orig_param_registry.items():
        if parameter.role == "osft_target":
            model.orig_param_registry[name] = replace(parameter, dtype=dtype)

    # post_fsdp2_wrap_synchronize_state_dict_across_procs broadcasts the
    # source dtype verbatim, including GPT-OSS's FP32 normalization weights.
    state_dict = model._lazy_init_og_state_dict
    if state_dict is None:
        return
    for name, weight in state_dict.items():
        if weight.is_floating_point() and weight.dtype != dtype:
            state_dict[name] = weight.to(dtype=dtype)


RESHARD_ALL_BLOCKS_ENV = "NOKA_OSFT_RESHARD_ALL_BLOCKS"


def _install_reshard_all_blocks() -> None:
    """Keep every FSDP2 block sharded between forwards.

    Mini Trainer wraps the last transformer block with
    ``reshard_after_forward=False``, so its unsharded parameters stay
    resident on the GPU for the whole run (gpt-oss-20b: ~1.5 GiB of a
    22 GiB card). Opt-in via NOKA_OSFT_RESHARD_ALL_BLOCKS=1 forces
    ``reshard_after_forward=True`` for every block, trading one extra
    all-gather per forward for that headroom.
    """
    if os.environ.get(RESHARD_ALL_BLOCKS_ENV) != "1":
        return

    import mini_trainer.setup_model_for_training as setup_module

    stock_fully_shard = setup_module.fully_shard

    @wraps(stock_fully_shard)
    def fully_shard_resharding(module, **kwargs):
        kwargs["reshard_after_forward"] = True
        return stock_fully_shard(module, **kwargs)

    setup_module.fully_shard = fully_shard_resharding


def main() -> None:
    # torchrun passes "-u" and Mini Trainer's script before its training flags.
    args = sys.argv[1:]
    if len(args) < 2 or args[0] != "-u" or Path(args[1]).parts[-2:] != ("mini_trainer", "train.py"):
        raise SystemExit("noka-osft-worker must be launched by torchrun for Mini Trainer")
    _, script, *training_args = args
    from mini_trainer import setup_model_for_training

    sys.argv = [script, *training_args]
    sys.stdout.reconfigure(line_buffering=True)
    _install_freeze_non_targets()
    _install_chunked_state_sync()
    _install_reshard_all_blocks()
    setup_model = setup_model_for_training.setup_model

    @wraps(setup_model)
    def setup_for_fsdp2(*args, **kwargs):
        model = setup_model(*args, **kwargs)
        if model.requires_fsdp2_initialization:
            _align_initial_state(model, kwargs["train_dtype"])
        return model

    setup_model_for_training.setup_model = setup_for_fsdp2
    runpy.run_path(script, run_name="__main__")
