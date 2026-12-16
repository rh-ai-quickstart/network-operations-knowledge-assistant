"""Training configuration for the OSFT trainer.

The CLI flags mirror the TrainJob trainer command the chart renders
(``chart/templates/osft-trainjob.yaml``), so the manifest is the single
place parameters are changed.
"""

import argparse
import math
import os
from dataclasses import dataclass

from common.checkpoint_manifest import COMMIT_PATTERN

# Recommended band (notebooks/osft/osft_finetune.ipynb): low preserves
# general telecom knowledge, high absorbs more runbook specificity.
RECOMMENDED_RATIO_BAND = (0.2, 0.3)
DEFAULT_TOKEN_LIMIT = 3072


@dataclass(frozen=True)
class TrainConfig:
    """One OSFT training run, as the TrainJob passes it in."""

    base_model: str
    train_data_path: str
    output_dir: str
    unfreeze_rank_ratio: float
    epochs: int
    effective_batch_size: int
    learning_rate: float
    seed: int = 0
    # s3:// URI (or local path) of a previously uploaded checkpoint to
    # continue from; empty = fresh run from base_model. base_model keys
    # the upload prefix and metadata, so it must match the resumed
    # checkpoint's base.
    resume_from_checkpoint: str = ""
    # In-cluster: the pod's emptyDir is destroyed on exit, so a run that
    # cannot reach S4 must fail loudly rather than exit green.
    upload_required: bool = False
    max_seq_len: int = DEFAULT_TOKEN_LIMIT
    max_tokens_per_gpu: int = DEFAULT_TOKEN_LIMIT
    base_revision: str = ""

    def __post_init__(self) -> None:
        if not self.base_model:
            raise ValueError("base model must not be empty")
        if self.base_revision and not COMMIT_PATTERN.fullmatch(self.base_revision):
            raise ValueError("base revision must be an immutable Hub commit SHA")
        if not 0 < self.unfreeze_rank_ratio <= 1:
            raise ValueError(
                f"unfreeze_rank_ratio must be in (0, 1], got {self.unfreeze_rank_ratio}"
            )
        if self.epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {self.epochs}")
        if self.effective_batch_size < 1:
            raise ValueError(f"effective_batch_size must be >= 1, got {self.effective_batch_size}")
        # isfinite first: NaN slips through every ordered comparison.
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError(f"learning_rate must be a finite number > 0, got {self.learning_rate}")

        if self.max_seq_len < 2:
            raise ValueError("max_seq_len must be >= 2 for causal language modeling")
        if self.max_tokens_per_gpu < self.max_seq_len:
            raise ValueError("max_tokens_per_gpu must be >= max_seq_len")

    @classmethod
    def from_cli(cls, argv: list[str] | None = None) -> "TrainConfig":
        parser = argparse.ArgumentParser(prog="noka_osft.train")
        parser.add_argument("--base-model", required=True)
        parser.add_argument("--base-revision", default="")
        parser.add_argument("--train-data-path", required=True)
        parser.add_argument("--output-dir", required=True)
        parser.add_argument("--unfreeze-rank-ratio", type=float, required=True)
        parser.add_argument("--epochs", type=int, default=3)
        parser.add_argument("--effective-batch-size", type=int, default=32)
        parser.add_argument("--learning-rate", type=float, default=1e-4)
        parser.add_argument("--seed", type=int, default=0)
        parser.add_argument(
            "--max-seq-len", type=int, default=os.getenv("OSFT_MAX_SEQ_LEN", DEFAULT_TOKEN_LIMIT)
        )
        parser.add_argument(
            "--max-tokens-per-gpu",
            type=int,
            default=os.getenv("OSFT_MAX_TOKENS_PER_GPU", DEFAULT_TOKEN_LIMIT),
        )
        parser.add_argument(
            "--resume-from-checkpoint",
            default="",
            help="s3:// URI (or local path) of a previously uploaded "
            "checkpoint to continue training from — empty trains fresh "
            "from the base model",
        )
        parser.add_argument(
            "--upload-required",
            action="store_true",
            help="fail when the S4 env is not configured (in-cluster: the "
            "checkpoint must be uploaded before the pod's emptyDir is gone)",
        )
        return cls(**vars(parser.parse_args(argv)))
