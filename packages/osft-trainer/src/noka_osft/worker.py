"""Keep Mini Trainer 0.9.0's lazy FSDP2 loading in the requested dtype."""

import os
import runpy
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from functools import wraps
from pathlib import Path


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


def main() -> None:
    # torchrun passes "-u" and Mini Trainer's script before its training flags.
    args = sys.argv[1:]
    if len(args) < 2 or args[0] != "-u" or Path(args[1]).parts[-2:] != ("mini_trainer", "train.py"):
        raise SystemExit("noka-osft-worker must be launched by torchrun for Mini Trainer")
    _, script, *training_args = args
    from mini_trainer import setup_model_for_training

    sys.argv = [script, *training_args]
    sys.stdout.reconfigure(line_buffering=True)
    setup_model = setup_model_for_training.setup_model

    @wraps(setup_model)
    def setup_for_fsdp2(*args, **kwargs):
        model = setup_model(*args, **kwargs)
        if model.requires_fsdp2_initialization:
            _align_initial_state(model, kwargs["train_dtype"])
        return model

    setup_model_for_training.setup_model = setup_for_fsdp2
    runpy.run_path(script, run_name="__main__")
