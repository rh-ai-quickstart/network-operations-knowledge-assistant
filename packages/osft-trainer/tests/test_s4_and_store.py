"""S4 wiring: source resolution, checkpoint upload, settings."""

import pytest
from noka_osft.checkpoint_store import (
    COMPLETE_MARKER,
    CheckpointUploadError,
    checkpoint_s3_prefix,
    upload_checkpoint,
    uploaded_checkpoint_uri,
)
from noka_osft.s4 import S4Settings, parse_s3_uri
from noka_osft.sources import read_train_data


class FakeS3Client:
    """Records puts/uploads/deletes; list_objects_v2 fakes pagination.

    ``page_size`` mimics S3's ≤1000-keys-per-page behavior (token = the
    index of the next key), so the pagination handling in
    ``_existing_keys`` is actually exercised.
    """

    def __init__(self, existing_keys=(), page_size=None):
        self.existing_keys = set(existing_keys)
        self.page_size = page_size
        self.uploads = []
        self.deletes = []
        self.operations = []  # ("upload"|"delete", key) in call order
        self.objects = {}

    def list_objects_v2(self, Bucket, Prefix, ContinuationToken=None):
        keys = [key for key in sorted(self.existing_keys) if key.startswith(Prefix)]
        if self.page_size is None:
            return {"Contents": [{"Key": key} for key in keys]}
        start = int(ContinuationToken or 0)
        page = {"Contents": [{"Key": key} for key in keys[start : start + self.page_size]]}
        if start + self.page_size < len(keys):
            page["IsTruncated"] = True
            page["NextContinuationToken"] = str(start + self.page_size)
        return page

    def upload_file(self, path, bucket, key):
        self.uploads.append((bucket, key))
        self.operations.append(("upload", key))
        self.existing_keys.add(key)

    def put_object(self, Bucket, Key, Body):
        self.uploads.append((Bucket, Key))
        self.operations.append(("upload", Key))
        self.existing_keys.add(Key)

    def delete_objects(self, Bucket, Delete):
        for entry in Delete["Objects"]:
            self.deletes.append((Bucket, entry["Key"]))
            self.operations.append(("delete", entry["Key"]))
            self.existing_keys.discard(entry["Key"])

    def get_object(self, Bucket, Key):
        class Body:
            def read(self):
                return self.content.encode("utf-8")

        body = Body()
        body.content = self.objects[(Bucket, Key)]
        return {"Body": body}


def settings():
    return S4Settings(
        endpoint="http://s4:7480",
        access_key="k",
        secret_key="s",
        bucket="noka-artifacts",
        secure=False,
    )


# ─── sources ───────────────────────────────────────────────────────


def test_read_train_data_local_path(tmp_path):
    path = tmp_path / "sdg_output.jsonl"
    path.write_text('{"instruction": "u", "response": "a"}\n', encoding="utf-8")
    assert '"instruction"' in read_train_data(str(path))


def test_read_train_data_s3_uri():
    client = FakeS3Client()
    client.objects[("noka-artifacts", "sdg/sdg_output.jsonl")] = '{"question": "q"}'
    text = read_train_data(
        "s3://noka-artifacts/sdg/sdg_output.jsonl", settings=settings(), client=client
    )
    assert text == '{"question": "q"}'


def test_parse_s3_uri():
    assert parse_s3_uri("s3://bucket/a/b.jsonl") == ("bucket", "a/b.jsonl")
    with pytest.raises(ValueError, match="s3://bucket/key"):
        parse_s3_uri("s3://nokey")


# ─── checkpoint store ──────────────────────────────────────────────


def test_checkpoint_prefix_is_raw_not_gated():
    # Must NOT collide with checkpoint_sync's gated prefix
    # (models/<base>/osft/<name>): the two flows would overwrite each
    # other's artifacts. (The gate itself cannot be bypassed by a raw
    # marker: sync_checkpoint parses the gate report and refuses a
    # failed one before its own staging marker is considered.)
    prefix = checkpoint_s3_prefix("openai/gpt-oss-20b", "run-1")
    assert prefix == "checkpoints/openai_gpt-oss-20b/run-1"
    assert not prefix.startswith("models/")


def test_checkpoint_prefix_env_override(monkeypatch):
    monkeypatch.setenv("CHECKPOINT_S3_PREFIX", "raw-checkpoints")
    assert checkpoint_s3_prefix("m", "r") == "raw-checkpoints/m/r"


def test_upload_checkpoint_writes_all_files_then_marker(tmp_path):
    checkpoint = tmp_path / "model"
    (checkpoint / "sub").mkdir(parents=True)
    (checkpoint / "model.safetensors").write_bytes(b"w")
    (checkpoint / "sub" / "tokenizer.json").write_bytes(b"t")

    client = FakeS3Client()
    uri = upload_checkpoint(
        checkpoint, "openai/gpt-oss-20b", "run-1", settings=settings(), client=client
    )

    assert uri == "s3://noka-artifacts/checkpoints/openai_gpt-oss-20b/run-1"
    keys = [key for _, key in client.uploads]
    assert keys[-1] == "checkpoints/openai_gpt-oss-20b/run-1/" + COMPLETE_MARKER
    assert "checkpoints/openai_gpt-oss-20b/run-1/model.safetensors" in keys
    assert "checkpoints/openai_gpt-oss-20b/run-1/sub/tokenizer.json" in keys


def test_upload_checkpoint_skips_when_marker_present(tmp_path):
    checkpoint = tmp_path / "model"
    checkpoint.mkdir()
    (checkpoint / "model.safetensors").write_bytes(b"w")
    marker = "checkpoints/openai_gpt-oss-20b/model/" + COMPLETE_MARKER
    client = FakeS3Client(existing_keys=[marker])

    uri = upload_checkpoint(checkpoint, "openai/gpt-oss-20b", settings=settings(), client=client)

    assert client.uploads == []
    assert uri.endswith("/checkpoints/openai_gpt-oss-20b/model")


def test_upload_checkpoint_resumes_partial_upload(tmp_path):
    # A crash mid-upload leaves files but no marker: the retry must
    # re-upload everything (object writes overwrite) and put the marker
    # last — the partial state must never look complete.
    checkpoint = tmp_path / "model"
    checkpoint.mkdir()
    (checkpoint / "model.safetensors").write_bytes(b"w-new")
    partial_key = "checkpoints/openai_gpt-oss-20b/run-1/model.safetensors"
    client = FakeS3Client(existing_keys=[partial_key])  # partial: no marker

    uri = upload_checkpoint(
        checkpoint, "openai/gpt-oss-20b", "run-1", settings=settings(), client=client
    )

    assert uri == "s3://noka-artifacts/checkpoints/openai_gpt-oss-20b/run-1"
    keys = [key for _, key in client.uploads]
    # The stale object is overwritten, not trusted...
    assert partial_key in keys
    # ...and the marker is written last.
    assert keys[-1] == "checkpoints/openai_gpt-oss-20b/run-1/" + COMPLETE_MARKER
    # Keys that are part of the new upload are overwritten, not deleted.
    assert client.deletes == []


def test_upload_checkpoint_deletes_stale_objects_before_re_upload(tmp_path):
    # A run preempted mid-upload (no marker — name reuse is legal,
    # preflight passes) followed by a re-run of the same checkpointName
    # with a DIFFERENT file set (different base model under the same
    # name, or a re-pushed image with a changed sharding layout): object
    # writes only overwrite keys present in both runs, so run-1-only
    # objects would survive under a now-_complete prefix and the prefix
    # content would equal no single checkpoint. They must be deleted
    # before the re-upload.
    checkpoint = tmp_path / "model"
    checkpoint.mkdir()
    (checkpoint / "model-00001-of-00002.safetensors").write_bytes(b"w")
    (checkpoint / "model-00002-of-00002.safetensors").write_bytes(b"w")
    stale_keys = [
        "checkpoints/openai_gpt-oss-20b/run-1/model-old-sharding.safetensors",
        "checkpoints/openai_gpt-oss-20b/run-1/old-format/model.safetensors",
    ]
    client = FakeS3Client(existing_keys=stale_keys)  # partial: no marker

    upload_checkpoint(checkpoint, "openai/gpt-oss-20b", "run-1", settings=settings(), client=client)

    assert sorted(key for _, key in client.deletes) == sorted(stale_keys)
    # Deleted before any upload: the prefix is never left holding a mix
    # of the two runs' objects.
    kinds = [kind for kind, _ in client.operations]
    assert kinds == ["delete"] * len(client.deletes) + ["upload"] * len(client.uploads)
    keys = [key for _, key in client.uploads]
    assert keys[-1] == "checkpoints/openai_gpt-oss-20b/run-1/" + COMPLETE_MARKER
    assert not any(key in keys for key in stale_keys)


def test_uploaded_checkpoint_uri_follows_pagination():
    # Keys accumulate across runs under a shared prefix and S3 returns
    # at most 1000 per list_objects_v2 page: the marker (and the
    # reused-name refusal built on it) must survive pagination. The
    # filler keys sort before the marker, so it lands on page 2.
    prefix = "checkpoints/openai_gpt-oss-20b/run-1"
    filler = {f"{prefix}/0-filler-{index:04d}" for index in range(1500)}
    marker = f"{prefix}/{COMPLETE_MARKER}"
    client = FakeS3Client(existing_keys=filler | {marker}, page_size=1000)

    uri = uploaded_checkpoint_uri("openai/gpt-oss-20b", "run-1", settings=settings(), client=client)

    assert uri == f"s3://noka-artifacts/{prefix}"


def test_uploaded_checkpoint_uri_detects_completed_upload():
    marker = "checkpoints/openai_gpt-oss-20b/run-1/" + COMPLETE_MARKER
    client = FakeS3Client(existing_keys=[marker])
    uri = uploaded_checkpoint_uri("openai/gpt-oss-20b", "run-1", settings=settings(), client=client)
    assert uri == "s3://noka-artifacts/checkpoints/openai_gpt-oss-20b/run-1"


def test_uploaded_checkpoint_uri_ignores_partial_upload():
    # Files without the marker are a partial upload, not a completed one.
    client = FakeS3Client(existing_keys=["checkpoints/openai_gpt-oss-20b/run-1/model.safetensors"])
    assert (
        uploaded_checkpoint_uri("openai/gpt-oss-20b", "run-1", settings=settings(), client=client)
        is None
    )


def test_uploaded_checkpoint_uri_none_when_prefix_absent():
    client = FakeS3Client()
    result = uploaded_checkpoint_uri(
        "openai/gpt-oss-20b", "run-1", settings=settings(), client=client
    )
    assert result is None


def test_upload_checkpoint_empty_dir_is_an_error(tmp_path):
    with pytest.raises(CheckpointUploadError, match="missing or empty"):
        upload_checkpoint(tmp_path, "m", settings=settings(), client=FakeS3Client())


def test_settings_from_env(monkeypatch):
    for name in ("S4_ENDPOINT", "S4_ACCESS_KEY", "S4_SECRET_KEY", "S4_BUCKET"):
        monkeypatch.setenv(name, "")
    monkeypatch.setenv("S4_ENDPOINT", "http://s4:7480")
    monkeypatch.setenv("S4_ACCESS_KEY", "k")
    monkeypatch.setenv("S4_SECRET_KEY", "s")
    monkeypatch.setenv("S4_BUCKET", "b")
    assert S4Settings.from_env().configured()
    monkeypatch.setenv("S4_BUCKET", "")
    assert not S4Settings.from_env().configured()
