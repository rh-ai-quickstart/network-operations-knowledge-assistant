"""Training configuration for the OSFT trainer.

The CLI flags mirror the TrainJob trainer command the chart renders
(``chart/templates/osft-trainjob.yaml``), so the manifest is the single
place parameters are changed.
"""

import argparse
import math
from dataclasses import dataclass

# Recommended band for runbook knowledge infusion (see
# notebooks/osft/osft_finetune.ipynb): low preserves general telecom
# knowledge (lm-eval MCQ leg), high absorbs more runbook specificity
# (RAGAS faithfulness leg).
RECOMMENDED_RATIO_BAND = (0.2, 0.3)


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
    # Incremental refresh (GAP-05): s3:// URI (or local path) of a
    # previously uploaded checkpoint to CONTINUE training from —
    # typically the previous promoted checkpoint, resolved with
    # bootstrap's checkpoint_sync.resolve_training_base. Empty = fresh
    # run from base_model. base_model still names the served model id
    # either way (it keys the raw upload prefix and the metadata), so
    # it must match the resumed checkpoint's base. The value lands in
    # train_metadata.json via asdict(config) — the run's lineage.
    resume_from_checkpoint: str = ""
    # In-cluster (the chart's TrainJob passes --upload-required): a run
    # whose checkpoint cannot reach S4 must fail loudly — the trainer
    # pod's emptyDir is destroyed on exit, so a green run without an
    # upload is silent artifact loss. Local/Workbench runs leave it off
    # and keep the checkpoint on disk.
    upload_required: bool = False

    def __post_init__(self) -> None:
        if not self.base_model:
            raise ValueError("base model must not be empty")
        if not 0 < self.unfreeze_rank_ratio <= 1:
            raise ValueError(
                f"unfreeze_rank_ratio must be in (0, 1], got {self.unfreeze_rank_ratio}"
            )
        if self.epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {self.epochs}")
        if self.effective_batch_size < 1:
            raise ValueError(f"effective_batch_size must be >= 1, got {self.effective_batch_size}")
        # isfinite first: NaN slips through every ordered comparison
        # (nan <= 0 is False), and a NaN learning rate folds NaN into the
        # merged weights with a green exit.
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError(f"learning_rate must be a finite number > 0, got {self.learning_rate}")

    @property
    def gradient_accumulation_steps(self) -> int:
        """Per-sample steps per optimizer step (micro-batch is one sample)."""
        return self.effective_batch_size

    @classmethod
    def from_cli(cls, argv: list[str] | None = None) -> "TrainConfig":
        parser = argparse.ArgumentParser(prog="noka_osft.train")
        parser.add_argument("--base-model", required=True)
        parser.add_argument("--train-data-path", required=True)
        parser.add_argument("--output-dir", required=True)
        parser.add_argument("--unfreeze-rank-ratio", type=float, required=True)
        parser.add_argument("--epochs", type=int, default=3)
        parser.add_argument("--effective-batch-size", type=int, default=32)
        parser.add_argument("--learning-rate", type=float, default=1e-4)
        parser.add_argument("--seed", type=int, default=0)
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
