"""Test the OSFT launcher and checkpoint lifecycle without a GPU."""

import json
import sys
from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
from noka_osft import train, worker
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


def test_empty_training_metrics_prevent_upload(config, configure_upload, training_hub):
    def write_no_steps(**kwargs):
        work_dir = Path(kwargs["ckpt_output_dir"])
        save_final_checkpoint(work_dir)
        (work_dir / "training_metrics_0.jsonl").write_text("", encoding="utf-8")

    _, upload = configure_upload
    training_hub.side_effect = write_no_steps
    with pytest.raises(RuntimeError, match="no recorded steps"):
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


def test_token_clipping_rejects_tool_conversation_that_drops_final_answer():
    """Unmasking Turn 2 (tool call) must not hide right-truncation of Turn 4."""
    # Span 1 (tool call) at indices [2, 3]; tool output masked at [4, 5, 6];
    # Span 2 (final assistant answer) occupies indices [7, 8].
    encoded = {
        "input_ids": [1, 2, 3, 4, 5, 6, 7, 8, 9],
        "labels": [-100, -100, 3, 4, -100, -100, -100, 8, 9],
    }
    # At limit=6, Turn 4 is dropped completely.
    with pytest.raises(SampleError, match="would truncate the final assistant turn"):
        train._truncate_sample(encoded, limit=6)
    # At limit=8, the tail of Turn 4 (trailing citation marker / EOS) is clipped.
    with pytest.raises(SampleError, match="would truncate the final assistant turn"):
        train._truncate_sample(encoded, limit=8)

    # Once limit covers the entire final answer, truncation succeeds.
    kept = train._truncate_sample(encoded, limit=9)
    assert kept["labels"][-2:] == [8, 9]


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


def test_freeze_non_targets_patch_gates_on_env(monkeypatch):
    """The wrapper widens only the GPT-OSS branch, only when opted in."""
    setup_model_for_training = pytest.importorskip("mini_trainer.setup_model_for_training")
    gpt_oss_utils = pytest.importorskip("mini_trainer.gpt_oss_utils")
    torch = pytest.importorskip("torch")
    from noka_osft.worker import _install_freeze_non_targets

    def fake_stock_freeze(model) -> bool:
        return model.is_gpt_oss

    monkeypatch.setattr(setup_model_for_training, "freeze_router_params", fake_stock_freeze)
    _install_freeze_non_targets()

    def make_model(is_gpt_oss: bool):
        expert = torch.nn.Parameter(torch.zeros(1))
        # The lazy OSFT decomposition registers the trainable low-rank
        # factors as an ``osft_params`` submodule during from_pretrained,
        # before freeze_router_params runs; the freeze must keep them.
        factor = torch.nn.Parameter(torch.zeros(1))
        named = [
            ("experts.w", expert),
            ("layers.0.self_attn.q_proj.osft_params.U_low", factor),
        ]
        return (
            SimpleNamespace(is_gpt_oss=is_gpt_oss, named_parameters=lambda: named),
            expert,
            factor,
        )

    monkeypatch.setenv("NOKA_OSFT_FREEZE_NON_TARGETS", "1")
    model, expert, factor = make_model(is_gpt_oss=True)
    assert setup_model_for_training.freeze_router_params(model) is True
    assert expert.requires_grad is False
    assert factor.requires_grad is True

    monkeypatch.delenv("NOKA_OSFT_FREEZE_NON_TARGETS")
    model, expert, factor = make_model(is_gpt_oss=True)
    assert setup_model_for_training.freeze_router_params(model) is True
    assert expert.requires_grad is True
    assert factor.requires_grad is True

    monkeypatch.setenv("NOKA_OSFT_FREEZE_NON_TARGETS", "1")
    model, expert, factor = make_model(is_gpt_oss=False)
    assert setup_model_for_training.freeze_router_params(model) is False
    assert expert.requires_grad is True
    assert factor.requires_grad is True

    assert gpt_oss_utils.freeze_router_params is setup_model_for_training.freeze_router_params


def test_reshard_all_blocks_patch_gates_on_env(monkeypatch):
    """Opted in, every fully_shard call forces reshard_after_forward."""
    setup_model_for_training = pytest.importorskip("mini_trainer.setup_model_for_training")
    from noka_osft.worker import _install_reshard_all_blocks

    calls: list[dict] = []

    def fake_fully_shard(module, **kwargs):
        calls.append(kwargs)

    monkeypatch.setattr(setup_model_for_training, "fully_shard", fake_fully_shard)

    monkeypatch.delenv("NOKA_OSFT_RESHARD_ALL_BLOCKS", raising=False)
    _install_reshard_all_blocks()
    setup_model_for_training.fully_shard(object(), reshard_after_forward=False)
    assert calls[-1]["reshard_after_forward"] is False

    monkeypatch.setenv("NOKA_OSFT_RESHARD_ALL_BLOCKS", "1")
    _install_reshard_all_blocks()
    setup_model_for_training.fully_shard(object(), reshard_after_forward=False)
    setup_model_for_training.fully_shard(object(), mesh=None)
    assert [call["reshard_after_forward"] for call in calls[-2:]] == [True, True]


class TestVerifyParent:
    @staticmethod
    def write_parent(tmp_path, metadata):
        parent = tmp_path / "parent"
        parent.mkdir()
        (parent / train.METADATA_FILENAME).write_text(json.dumps(metadata) + "\n", encoding="utf-8")
        return parent

    def test_base_model_mismatch_rejected_without_pinned_revision(self, config, tmp_path):
        parent = self.write_parent(tmp_path, {"base_model": "Qwen/Qwen3-4B", "base_revision": ""})
        with pytest.raises(ValueError, match="does not match this run's base model"):
            train._verify_parent(parent, config)

    def test_base_revision_mismatch_rejected(self, config, tmp_path):
        parent = self.write_parent(tmp_path, {"base_model": BASE_MODEL, "base_revision": "a" * 40})
        pinned = replace(config, base_revision="b" * 40)
        with pytest.raises(ValueError, match="does not match the pinned"):
            train._verify_parent(parent, pinned)

    def test_matching_parent_passes(self, config, tmp_path):
        parent = self.write_parent(
            tmp_path,
            {
                "base_model": BASE_MODEL,
                "base_revision": "",
                "unfreeze_rank_ratio": config.unfreeze_rank_ratio,
                "target_patterns": train.GPT_OSS_TARGETS,
            },
        )
        train._verify_parent(parent, config)

    def test_mismatched_unfreeze_rank_ratio_rejected(self, config, tmp_path):
        parent = self.write_parent(
            tmp_path,
            {
                "base_model": BASE_MODEL,
                "base_revision": "",
                "unfreeze_rank_ratio": 0.25,
                "target_patterns": train.GPT_OSS_TARGETS,
            },
        )
        differing = replace(config, unfreeze_rank_ratio=0.5)
        with pytest.raises(ValueError, match="unfreeze_rank_ratio=0.25"):
            train._verify_parent(parent, differing)

    def test_mismatched_target_patterns_rejected(self, config, tmp_path, monkeypatch):
        parent = self.write_parent(
            tmp_path,
            {
                "base_model": BASE_MODEL,
                "base_revision": "",
                "unfreeze_rank_ratio": config.unfreeze_rank_ratio,
                "target_patterns": ["self_attn.q_proj"],
            },
        )
        monkeypatch.setenv("OSFT_TARGET_PATTERNS", "self_attn.q_proj, self_attn.v_proj")
        with pytest.raises(ValueError, match="target_patterns="):
            train._verify_parent(parent, config)

    def test_parent_without_plan_fields_warns_and_proceeds(self, config, tmp_path, caplog):
        parent = self.write_parent(tmp_path, {"base_model": BASE_MODEL, "base_revision": ""})
        with caplog.at_level("WARNING", logger="noka_osft.train"):
            train._verify_parent(parent, config)
        warnings = [
            record.message for record in caplog.records if "does not record" in record.message
        ]
        assert len(warnings) == 2

    def test_parent_without_metadata_warns_and_proceeds(self, config, tmp_path, caplog):
        parent = tmp_path / "parent"
        parent.mkdir()
        with caplog.at_level("WARNING", logger="noka_osft.train"):
            train._verify_parent(parent, config)
        assert any("no train_metadata.json" in record.message for record in caplog.records)

    def test_publish_records_target_patterns(self, config, configure_upload, training_hub):
        train.run_training(config)
        metadata = json.loads(
            (Path(config.output_dir) / train.METADATA_FILENAME).read_text(encoding="utf-8")
        )
        assert metadata["target_patterns"] == train.GPT_OSS_TARGETS


class TestTargetPatterns:
    def test_gpt_oss_defaults_when_unset(self, config, monkeypatch):
        monkeypatch.delenv("OSFT_TARGET_PATTERNS", raising=False)
        assert train._target_patterns(config) == train.GPT_OSS_TARGETS

    def test_non_gpt_oss_defaults_to_backend_choice(self, config, monkeypatch):
        monkeypatch.delenv("OSFT_TARGET_PATTERNS", raising=False)
        narrow = replace(config, base_model="Qwen/Qwen3-1.7B")
        assert train._target_patterns(narrow) is None

    def test_env_override_parses_comma_list(self, config, monkeypatch):
        monkeypatch.setenv("OSFT_TARGET_PATTERNS", "self_attn.q_proj, self_attn.v_proj")
        assert train._target_patterns(config) == ["self_attn.q_proj", "self_attn.v_proj"]

    def test_malformed_override_is_rejected(self, config, monkeypatch):
        for bad in ("q_proj", "self_attn..q_proj", ","):
            monkeypatch.setenv("OSFT_TARGET_PATTERNS", bad)
            with pytest.raises(ValueError, match="OSFT_TARGET_PATTERNS"):
                train._target_patterns(config)


class TestPreserveFailureLogs:
    def test_uploads_logs_to_s4_when_configured(self, tmp_path, monkeypatch):
        work_dir = tmp_path / "noka-osft-abc123"
        work_dir.mkdir()
        (work_dir / "training_log_node2.log").write_text("boom\n", encoding="utf-8")
        client = Mock()
        monkeypatch.setattr(train, "s4_client", lambda settings: client)
        settings = Mock()
        settings.configured.return_value = True
        settings.bucket = "noka-artifacts"

        train._preserve_failure_logs(work_dir, settings)

        assert client.put_object.call_count == 1
        _, kwargs = client.put_object.call_args
        assert kwargs["Bucket"] == "noka-artifacts"
        assert kwargs["Key"].startswith("failed-run-logs/")
        assert kwargs["Key"].endswith("/training_log_node2.log")
        assert kwargs["Body"] == b"boom\n"
        assert not (tmp_path / "failed-run-logs").exists()

    def test_falls_back_to_a_local_copy_without_s4(self, tmp_path):
        work_dir = tmp_path / "noka-osft-abc123"
        work_dir.mkdir()
        (work_dir / "training_log_node2.log").write_text("boom\n", encoding="utf-8")
        (work_dir / "other.txt").write_text("ignored\n", encoding="utf-8")
        settings = Mock()
        settings.configured.return_value = False

        train._preserve_failure_logs(work_dir, settings)

        kept = sorted((tmp_path / "failed-run-logs").iterdir())
        assert len(kept) == 1
        copied = sorted(kept[0].glob("training_log_*"))
        assert [log.name for log in copied] == ["training_log_node2.log"]
        assert copied[0].read_text(encoding="utf-8") == "boom\n"

    def test_upload_failure_still_writes_the_local_copy(self, tmp_path, monkeypatch):
        work_dir = tmp_path / "noka-osft-abc123"
        work_dir.mkdir()
        (work_dir / "training_log_node2.log").write_text("boom\n", encoding="utf-8")
        monkeypatch.setattr(train, "s4_client", Mock(side_effect=RuntimeError("s4 down")))
        settings = Mock()
        settings.configured.return_value = True
        settings.bucket = "noka-artifacts"

        train._preserve_failure_logs(work_dir, settings)

        copied = sorted(sorted((tmp_path / "failed-run-logs").iterdir())[0].glob("training_log_*"))
        assert copied[0].read_text(encoding="utf-8") == "boom\n"

    def test_no_logs_is_a_noop(self, tmp_path):
        work_dir = tmp_path / "noka-osft-clean"
        work_dir.mkdir()
        train._preserve_failure_logs(work_dir, Mock(configured=lambda: False))
        assert not (tmp_path / "failed-run-logs").exists()


class TestChunkedStateSync:
    def test_chunks_respect_the_byte_budget(self):
        def fake_tensor(mib):
            return SimpleNamespace(numel=lambda m=mib: m * 1024 * 1024 // 2, element_size=lambda: 2)

        state = {"a": fake_tensor(1200), "b": fake_tensor(1200), "c": fake_tensor(600)}
        chunks = worker._chunk_keys_by_bytes(state, 2048 * 1024 * 1024)
        assert chunks == [["a"], ["b", "c"]]

    def test_oversized_tensor_forms_its_own_chunk(self):
        def fake_tensor(mib):
            return SimpleNamespace(numel=lambda m=mib: m * 1024 * 1024 // 2, element_size=lambda: 2)

        state = {"small": fake_tensor(100), "huge": fake_tensor(4000), "tail": fake_tensor(100)}
        chunks = worker._chunk_keys_by_bytes(state, 1024 * 1024 * 1024)
        assert chunks == [["small"], ["huge"], ["tail"]]

    def test_patch_gates_on_env(self, monkeypatch):
        osft_utils = pytest.importorskip("mini_trainer.osft_utils")
        setup_module = pytest.importorskip("mini_trainer.setup_model_for_training")

        stock = osft_utils.create_osft_model_class
        monkeypatch.delenv("NOKA_OSFT_SYNC_CHUNK_GIB", raising=False)
        worker._install_chunked_state_sync()
        assert osft_utils.create_osft_model_class is stock
        assert setup_module.create_osft_model_class is stock

        monkeypatch.setenv("NOKA_OSFT_SYNC_CHUNK_GIB", "2")
        worker._install_chunked_state_sync()
        assert osft_utils.create_osft_model_class is not stock
        # Both live references must resolve to the same wrapped factory.
        assert setup_module.create_osft_model_class is osft_utils.create_osft_model_class
        # Restore so other tests see the stock factory.
        osft_utils.create_osft_model_class = stock
        setup_module.create_osft_model_class = stock


def test_require_json_arguments_accepts_single_encoded_object():
    # The correct rendering: |tojson applied to a dict yields raw JSON.
    train._require_json_arguments(
        "<|start|>assistant to=functions.file_search<|channel|>commentary json"
        '<|message|>{"query": "cell outage"}<|call|>'
    )


def test_require_json_arguments_rejects_double_encoded():
    # |tojson applied to the wire-format string escapes and wraps it in
    # quotes; training on this form is what made the serving model emit
    # arguments OGX cannot parse as an object.
    with pytest.raises(ValueError, match="single-encoded JSON object"):
        train._require_json_arguments(
            "<|start|>assistant to=functions.file_search<|channel|>commentary json"
            '<|message|>"{\\"query\\": \\"cell outage\\"}"<|call|>'
        )


def test_require_json_arguments_rejects_non_object_json():
    with pytest.raises(ValueError, match="single-encoded JSON object"):
        train._require_json_arguments(
            "<|start|>assistant to=functions.file_search<|channel|>commentary json"
            '<|message|>["query"]<|call|>'
        )


def test_require_json_arguments_rejects_unparseable_arguments():
    with pytest.raises(ValueError, match="not JSON"):
        train._require_json_arguments(
            "<|start|>assistant to=functions.file_search<|channel|>commentary json"
            "<|message|>{not json}<|call|>"
        )
