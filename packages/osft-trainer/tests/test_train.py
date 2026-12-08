"""Test the OSFT launcher and checkpoint lifecycle without a GPU."""

import json
import sys
from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
from noka_osft import train
from noka_osft.checkpoint_store import CheckpointUploadError, UploadResult
from noka_osft.config import TrainConfig
from noka_osft.samples import SampleError
from noka_osft.worker import _align_initial_state

BASE_MODEL = "openai/gpt-oss-20b"
CHECKPOINT_URI = "s3://noka-artifacts/checkpoints/openai_gpt-oss-20b/run-42"
SDG_ROW = {
    "messages": [
        {"role": "user", "content": "Which link failed?"},
        {"role": "assistant", "content": "Check the latest interface alarm."},
    ]
}
FINAL_FILES = {"config.json", "model.safetensors"}


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    for name in (
        "S4_ENDPOINT",
        "S4_ACCESS_KEY",
        "S4_SECRET_KEY",
        "S4_BUCKET",
        "CHECKPOINT_NAME",
        "PET_NODE_RANK",
    ):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def config(tmp_path):
    source = tmp_path / "sdg_output.jsonl"
    source.write_text(json.dumps(SDG_ROW) + "\n", encoding="utf-8")
    return TrainConfig(
        base_model=BASE_MODEL,
        train_data_path=str(source),
        output_dir=str(tmp_path / "output" / "model"),
        unfreeze_rank_ratio=0.25,
        epochs=2,
        effective_batch_size=4,
        learning_rate=1e-4,
        seed=7,
        max_seq_len=128,
        max_tokens_per_gpu=256,
    )


@pytest.fixture
def configure_upload(monkeypatch):
    for name, value in {
        "S4_ENDPOINT": "http://s4:7480",
        "S4_ACCESS_KEY": "k",
        "S4_SECRET_KEY": "s",
        "S4_BUCKET": "noka-artifacts",
        "CHECKPOINT_NAME": "run-42",
    }.items():
        monkeypatch.setenv(name, value)
    marker_probe = Mock(return_value=None)
    upload = Mock(return_value=UploadResult(uri=CHECKPOINT_URI, uploaded=True))
    monkeypatch.setattr(train, "uploaded_checkpoint_uri", marker_probe)
    monkeypatch.setattr(train, "upload_checkpoint", upload)
    return marker_probe, upload


def save_final_checkpoint(output_dir: Path) -> None:
    checkpoint = output_dir / "hf_format" / "samples_1"
    checkpoint.mkdir(parents=True)
    (checkpoint / "config.json").write_text('{"model_type": "gpt_oss"}', encoding="utf-8")
    (checkpoint / "model.safetensors").touch()
    (output_dir / "training_metrics_0.jsonl").write_text(
        '{"step": 1, "loss": 0.5, "grad_norm": 0.75}\n', encoding="utf-8"
    )


@pytest.mark.parametrize("sharded", [False, True])
def test_qwen3_export_keeps_weights_and_removes_generated_buffers(tmp_path, sharded):
    torch = pytest.importorskip("torch")
    safetensors = pytest.importorskip("safetensors.torch")
    weights = {"model.norm.weight": torch.ones(4)}
    buffers = dict.fromkeys(train.QWEN3_ROTARY_BUFFERS, torch.arange(4))
    tensors = {**weights, **{name: tensor.clone() for name, tensor in buffers.items()}}
    shard = "model-00001-of-00002.safetensors" if sharded else "model.safetensors"
    safetensors.save_file(tensors, tmp_path / shard, metadata={"format": "pt"})
    (tmp_path / "config.json").write_text('{"model_type": "qwen3"}')
    index_path = tmp_path / train.SAFETENSORS_INDEX
    if sharded:
        index_path.write_text(
            json.dumps(
                {
                    "metadata": {"total_size": sum(tensor.nbytes for tensor in tensors.values())},
                    "weight_map": dict.fromkeys(tensors, shard),
                }
            )
        )

    train._normalize_checkpoint(tmp_path)

    exported = safetensors.load_file(tmp_path / shard)
    assert exported.keys() == weights.keys()
    assert torch.equal(exported["model.norm.weight"], weights["model.norm.weight"])
    if sharded:
        index = json.loads(index_path.read_bytes())
        assert index["weight_map"] == dict.fromkeys(weights, shard)
        assert index["metadata"]["total_size"] == weights["model.norm.weight"].nbytes


@pytest.fixture
def training_hub(monkeypatch):
    def prepare_dataset(model_path, samples_path, data_path, max_seq_len):
        assert json.loads(samples_path.read_text(encoding="utf-8")) == SDG_ROW
        data_path.touch()
        return 1

    fake_backend = ModuleType("training_hub")
    fake_backend.osft = Mock(
        side_effect=lambda **kwargs: save_final_checkpoint(Path(kwargs["ckpt_output_dir"]))
    )
    monkeypatch.setitem(sys.modules, "training_hub", fake_backend)
    monkeypatch.setattr(train, "_prepare_dataset", Mock(side_effect=prepare_dataset))
    return fake_backend.osft


def test_coordinator_publishes_training_hub_final_checkpoint(
    config, configure_upload, training_hub
):
    _, upload = configure_upload
    output_dir = train.run_training(replace(config, upload_required=True))

    assert output_dir == Path(config.output_dir)
    assert {path.name for path in output_dir.iterdir()} == FINAL_FILES | {train.METADATA_FILENAME}
    metadata = json.loads((output_dir / train.METADATA_FILENAME).read_text(encoding="utf-8"))
    assert metadata["samples"] == 1
    assert metadata["base_model"] == BASE_MODEL
    assert metadata["max_seq_len"] == config.max_seq_len
    assert metadata["upload_required"] is True
    assert upload.call_args.args == (output_dir, BASE_MODEL)
    assert upload.call_args.kwargs["checkpoint_name"] == "run-42"
    assert training_hub.call_count == 1
    options = training_hub.call_args.kwargs
    assert options["model_path"] == BASE_MODEL
    assert options["use_processed_dataset"] is True
    assert options["max_seq_len"] == config.max_seq_len
    assert options["max_tokens_per_gpu"] == config.max_tokens_per_gpu
    assert options["num_epochs"] == config.epochs
    assert options["effective_batch_size"] == config.effective_batch_size
    assert options["unfreeze_rank_ratio"] == config.unfreeze_rank_ratio
    assert options["learning_rate"] == config.learning_rate
    assert options["seed"] == config.seed
    assert options["checkpoint_at_epoch"] is False
    assert options["save_final_checkpoint"] is True


def test_worker_trains_without_publishing(config, configure_upload, training_hub, monkeypatch):
    _, upload = configure_upload
    monkeypatch.setenv("PET_NODE_RANK", "1")
    training_hub.side_effect = None

    assert train.run_training(config) is None
    assert training_hub.call_count == 1
    assert not Path(config.output_dir).exists()
    upload.assert_not_called()


def test_resume_from_local_checkpoint_keeps_final_export_local(config, training_hub, tmp_path):
    local_checkpoint = tmp_path / "previous"
    output_dir = train.run_training(replace(config, resume_from_checkpoint=str(local_checkpoint)))

    assert training_hub.call_args.kwargs["model_path"] == str(local_checkpoint)
    assert (output_dir / "model.safetensors").is_file()


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        (None, "expected one final Hugging Face checkpoint"),
        (RuntimeError("backend failed"), "backend failed"),
    ],
)
def test_missing_export_or_backend_failure_prevents_upload(
    config, configure_upload, training_hub, failure, message
):
    _, upload = configure_upload
    training_hub.side_effect = failure
    with pytest.raises(RuntimeError, match=message):
        train.run_training(config)
    assert not Path(config.output_dir).exists()
    upload.assert_not_called()


def test_resume_download_supplies_staged_model(config, configure_upload, training_hub, monkeypatch):
    _, upload = configure_upload
    download = Mock(side_effect=lambda uri, destination, **kwargs: destination.mkdir())
    monkeypatch.setattr(train, "download_checkpoint", download)
    resume_uri = "s3://noka-artifacts/checkpoints/openai_gpt-oss-20b/previous"

    output_dir = train.run_training(replace(config, resume_from_checkpoint=resume_uri))

    source_uri, staged = download.call_args.args
    assert source_uri == resume_uri
    assert training_hub.call_args.kwargs["model_path"] == str(staged)
    assert upload.call_args.args == (output_dir, BASE_MODEL)
    metadata = json.loads((output_dir / train.METADATA_FILENAME).read_text(encoding="utf-8"))
    assert metadata["resume_from_checkpoint"] == resume_uri


def test_nonfinite_training_metrics_prevent_upload(config, configure_upload, training_hub):
    def diverge(**kwargs):
        work_dir = Path(kwargs["ckpt_output_dir"])
        save_final_checkpoint(work_dir)
        (work_dir / "training_metrics_0.jsonl").write_text(
            '{"step": 1, "loss": 0.5, "grad_norm": NaN}\n', encoding="utf-8"
        )

    _, upload = configure_upload
    training_hub.side_effect = diverge
    with pytest.raises(RuntimeError, match="non-finite training metrics"):
        train.run_training(config)
    upload.assert_not_called()


def test_refuses_missing_upload_settings_before_training(config):
    with pytest.raises(CheckpointUploadError, match="--upload-required"):
        train.run_training(replace(config, upload_required=True))
    assert not Path(config.output_dir).parent.exists()


def test_refuses_reused_checkpoint_before_training(config, configure_upload):
    marker_probe, upload = configure_upload
    marker_probe.return_value = CHECKPOINT_URI
    with pytest.raises(CheckpointUploadError, match="already uploaded"):
        train.run_training(config)
    assert not Path(config.output_dir).parent.exists()
    upload.assert_not_called()


def test_refuses_concurrent_upload_and_keeps_local_checkpoint(
    config, configure_upload, training_hub
):
    _, upload = configure_upload
    upload.return_value = UploadResult(uri=CHECKPOINT_URI, uploaded=False)
    with pytest.raises(CheckpointUploadError, match="concurrent run"):
        train.run_training(config)
    assert (Path(config.output_dir) / train.METADATA_FILENAME).is_file()


def test_refuses_occupied_output(config):
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True)
    sentinel = output_dir / "existing"
    sentinel.touch()

    with pytest.raises(FileExistsError, match="checkpoint output must be empty"):
        train.run_training(config)
    assert list(output_dir.iterdir()) == [sentinel]


@pytest.mark.parametrize(
    ("labels", "limit", "expected_ids", "expected_labels"),
    [
        ([-100, -100, 3, 4, 5, 6], 4, [1, 2, 3, 4], [-100, -100, 3, 4]),
        ([-100, -100, -100, -100, 5, 6], 3, [4, 5, 6], [-100, 5, 6]),
        ([-100, -100, 3, 4, 5, 6], 6, [1, 2, 3, 4, 5, 6], [-100, -100, 3, 4, 5, 6]),
    ],
)
def test_token_clipping_preserves_loss_alignment(labels, limit, expected_ids, expected_labels):
    encoded = {"input_ids": [1, 2, 3, 4, 5, 6], "labels": labels}

    assert train._truncate_sample(encoded, limit) == {
        "input_ids": expected_ids,
        "labels": expected_labels,
        "len": len(expected_ids),
    }


@pytest.mark.parametrize("labels", [[-100, -100], [1, -100]])
def test_token_clipping_rejects_no_causal_loss(labels):
    with pytest.raises(SampleError, match="no supervised tokens"):
        train._truncate_sample({"input_ids": [1, 2], "labels": labels}, 2)


def test_mini_trainer_reads_capped_tokens_and_counts_causal_labels(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    sampler = pytest.importorskip("mini_trainer.sampler")
    encoded = {"input_ids": [1, 2, 3, 4, 5, 6], "labels": [-100, -100, -100, 4, 5, 6]}
    data_path = tmp_path / "data.jsonl"
    data_path.write_text(json.dumps(train._truncate_sample(encoded, 4)) + "\n", encoding="utf-8")

    example = sampler.JsonlDataset(str(data_path), max_seq_len=4)[0]

    assert example["input_ids"].tolist() == [1, 2, 3, 4]
    assert example["labels"].tolist() == [-100, -100, -100, 4]
    assert example["num_loss_counted_tokens"] == 1


def test_worker_keeps_materialized_fsdp_state_in_training_dtype():
    torch = pytest.importorskip("torch")
    osft_utils = pytest.importorskip("mini_trainer.osft_utils")
    state = {"norm.weight": torch.ones(2), "integer": torch.arange(2)}
    model = SimpleNamespace(
        orig_param_registry={
            "attn.weight": osft_utils.ParamSpec("attn.weight", (2, 2), torch.float32, "osft_target")
        },
        _lazy_init_og_state_dict=state,
    )
    _align_initial_state(model, torch.bfloat16)

    assert model.orig_param_registry["attn.weight"].dtype == torch.bfloat16
    assert state["norm.weight"].dtype == torch.bfloat16
    assert state["integer"].dtype == torch.int64
