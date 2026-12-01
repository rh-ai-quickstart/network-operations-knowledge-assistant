"""TrainConfig CLI parsing and validation."""

import pytest
from noka_osft.config import TrainConfig

TRAIN_ARGS = [
    "--base-model=openai/gpt-oss-20b",
    "--train-data-path=s3://bucket/sdg/sdg_output.jsonl",
    "--output-dir=/output/model",
    "--unfreeze-rank-ratio=0.25",
    "--epochs=3",
    "--effective-batch-size=32",
    "--learning-rate=1e-4",
]


def test_from_cli_parses_the_trainjob_flags():
    config = TrainConfig.from_cli(TRAIN_ARGS)
    assert config.base_model == "openai/gpt-oss-20b"
    assert config.train_data_path == "s3://bucket/sdg/sdg_output.jsonl"
    assert config.output_dir == "/output/model"
    assert config.unfreeze_rank_ratio == 0.25
    assert config.epochs == 3
    assert config.effective_batch_size == 32
    assert config.learning_rate == 1e-4


def test_from_cli_defaults():
    config = TrainConfig.from_cli(TRAIN_ARGS[:4])
    assert config.epochs == 3
    assert config.effective_batch_size == 32
    assert config.learning_rate == 1e-4
    assert config.seed == 0


def test_gradient_accumulation_matches_effective_batch():
    assert TrainConfig.from_cli(TRAIN_ARGS).gradient_accumulation_steps == 32


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ("--unfreeze-rank-ratio=0", "unfreeze_rank_ratio"),
        ("--unfreeze-rank-ratio=1.5", "unfreeze_rank_ratio"),
        ("--epochs=0", "epochs"),
        ("--effective-batch-size=0", "effective_batch_size"),
        ("--learning-rate=0", "learning_rate"),
        ("--learning-rate=-1", "learning_rate"),
        # NaN slips through every ordered comparison (nan <= 0 is False):
        # without isfinite it folds NaN into the merged weights with a
        # green exit. inf is rejected for the same reason.
        ("--learning-rate=nan", "learning_rate"),
        ("--learning-rate=inf", "learning_rate"),
    ],
)
def test_out_of_range_values_are_rejected(overrides, message):
    flag = overrides.split("=")[0]
    args = [arg for arg in TRAIN_ARGS if not arg.startswith(flag)] + [overrides]
    with pytest.raises(ValueError, match=message):
        TrainConfig.from_cli(args)


def test_unfreeze_ratio_one_is_valid_full_rank():
    args = [arg for arg in TRAIN_ARGS if not arg.startswith("--unfreeze-rank-ratio")]
    assert TrainConfig.from_cli(args + ["--unfreeze-rank-ratio=1.0"]).unfreeze_rank_ratio == 1.0


def test_upload_required_flag_defaults_off_and_parses():
    assert TrainConfig.from_cli(TRAIN_ARGS).upload_required is False
    assert TrainConfig.from_cli(TRAIN_ARGS + ["--upload-required"]).upload_required is True


def test_resume_from_checkpoint_defaults_empty_and_parses():
    # Empty = fresh run from the base model; the chart renders the flag
    # unconditionally (osft.resumeFromCheckpoint), so the default must
    # round-trip through the CLI as "".
    assert TrainConfig.from_cli(TRAIN_ARGS).resume_from_checkpoint == ""
    resume_uri = "s3://noka-artifacts/checkpoints/openai_gpt-oss-20b/osft-20261201"
    config = TrainConfig.from_cli(TRAIN_ARGS + [f"--resume-from-checkpoint={resume_uri}"])
    assert config.resume_from_checkpoint == resume_uri
