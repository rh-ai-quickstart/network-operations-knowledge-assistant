"""S4 wiring: source resolution, checkpoint upload/download, settings."""

from pathlib import Path

import pytest
from noka_osft.checkpoint_store import (
    COMPLETE_MARKER,
    CheckpointDownloadError,
    CheckpointUploadError,
    checkpoint_s3_prefix,
    download_checkpoint,
    upload_checkpoint,
    uploaded_checkpoint_uri,
)
from noka_osft.s4 import S4Settings, parse_s3_uri
from noka_osft.sources import read_train_data


class FakeS3Client:
    """Records puts/uploads/deletes; list_objects_v2 fakes pagination.

    ``page_size`` mimics S3's ≤1000-keys-per-page behavior (token = the
    index of the next key), so the pagination handling in
    ``_existing_keys`` is actually exercised. ``delete_failures`` mimics
    boto3's per-object delete errors (HTTP 200 with an Errors list).
    """

    def __init__(self, existing_keys=(), page_size=None, delete_failures=()):
        self.existing_keys = set(existing_keys)
        self.page_size = page_size
        self.delete_failures = set(delete_failures)
        self.uploads = []
        self.downloads = []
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

    def upload_file(self, path, bucket, key, Config=None):  # noqa: N803
        self.uploads.append((bucket, key))
        self.operations.append(("upload", key))
        self.existing_keys.add(key)

    def put_object(self, Bucket, Key, Body):
        self.uploads.append((Bucket, Key))
        self.operations.append(("upload", Key))
        self.existing_keys.add(Key)

    def delete_objects(self, Bucket, Delete):
        errors = []
        for entry in Delete["Objects"]:
            key = entry["Key"]
            if key in self.delete_failures:
                errors.append({"Key": key, "Code": "AccessDenied", "Message": "denied"})
                continue
            self.deletes.append((Bucket, key))
            self.operations.append(("delete", key))
            self.existing_keys.discard(key)
        return {"Errors": errors} if errors else {}

    def download_file(self, bucket, key, path):
        self.downloads.append((bucket, key))
        Path(path).write_text(self.objects[(bucket, key)], encoding="utf-8")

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


def test_checkpoint_prefix_refuses_empty_or_path_like_names():
    # The name becomes the prefix's LAST segment, and the upload's
    # stale-key sweep deletes everything under it: "" (the --output-dir
    # . fallback) widens the boundary to every checkpoint of the base
    # model, and a "/" inside the name shifts it so the sweep no longer
    # recognizes the prefix's own marker — both delete the wrong
    # objects and still exit 0. Validated at the single choke point the
    # preflight, the marker probe, and the upload all go through.
    for name in ("", ".", "..", "model-1/", "/absolute", "a/b", "a\\b"):
        with pytest.raises(CheckpointUploadError, match="invalid checkpoint name"):
            checkpoint_s3_prefix("openai/gpt-oss-20b", name)


def test_upload_checkpoint_writes_all_files_then_marker(tmp_path):
    checkpoint = tmp_path / "model"
    (checkpoint / "sub").mkdir(parents=True)
    (checkpoint / "model.safetensors").write_bytes(b"w")
    (checkpoint / "sub" / "tokenizer.json").write_bytes(b"t")

    client = FakeS3Client()
    result = upload_checkpoint(
        checkpoint, "openai/gpt-oss-20b", "run-1", settings=settings(), client=client
    )

    assert result.uri == "s3://noka-artifacts/checkpoints/openai_gpt-oss-20b/run-1"
    assert result.uploaded is True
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

    result = upload_checkpoint(checkpoint, "openai/gpt-oss-20b", settings=settings(), client=client)

    assert client.uploads == []
    assert result.uploaded is False
    assert result.uri.endswith("/checkpoints/openai_gpt-oss-20b/model")


def test_upload_checkpoint_resumes_partial_upload(tmp_path):
    # A crash mid-upload leaves files but no marker: the retry must
    # re-upload everything (object writes overwrite) and put the marker
    # last — the partial state must never look complete.
    checkpoint = tmp_path / "model"
    checkpoint.mkdir()
    (checkpoint / "model.safetensors").write_bytes(b"w-new")
    partial_key = "checkpoints/openai_gpt-oss-20b/run-1/model.safetensors"
    client = FakeS3Client(existing_keys=[partial_key])  # partial: no marker

    result = upload_checkpoint(
        checkpoint, "openai/gpt-oss-20b", "run-1", settings=settings(), client=client
    )

    assert result.uri == "s3://noka-artifacts/checkpoints/openai_gpt-oss-20b/run-1"
    assert result.uploaded is True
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


def test_upload_checkpoint_never_touches_sibling_checkpoints(tmp_path):
    # S3 prefixes are raw string matches: listing run-1 also returns
    # run-1-v2 and run-10 objects. The stale sweep and the marker skip
    # must both stay inside run-1/ or a re-run of run-1 deletes (or is
    # skipped by) a sibling's completed checkpoint.
    checkpoint = tmp_path / "model"
    checkpoint.mkdir()
    (checkpoint / "model.safetensors").write_bytes(b"w")
    sibling_marker = "checkpoints/openai_gpt-oss-20b/run-1-v2/" + COMPLETE_MARKER
    sibling_keys = [
        sibling_marker,
        "checkpoints/openai_gpt-oss-20b/run-1-v2/model.safetensors",
        "checkpoints/openai_gpt-oss-20b/run-10/model.safetensors",
        "checkpoints/openai_gpt-oss-20b/run-1-v2-deep/extra.safetensors",
    ]
    client = FakeS3Client(existing_keys=sibling_keys)

    result = upload_checkpoint(
        checkpoint, "openai/gpt-oss-20b", "run-1", settings=settings(), client=client
    )

    assert result.uploaded is True
    assert client.deletes == []  # nothing under a sibling prefix was swept
    for key in sibling_keys:
        assert key in client.existing_keys  # siblings untouched


def test_uploaded_checkpoint_uri_ignores_sibling_markers():
    # A completed run-1-v2 must not make run-1 look already-uploaded:
    # the preflight would then refuse a legitimate fresh run.
    sibling_marker = "checkpoints/openai_gpt-oss-20b/run-1-v2/" + COMPLETE_MARKER
    client = FakeS3Client(existing_keys=[sibling_marker])
    assert (
        uploaded_checkpoint_uri("openai/gpt-oss-20b", "run-1", settings=settings(), client=client)
        is None
    )


def test_upload_checkpoint_raises_when_stale_delete_is_refused(tmp_path):
    # boto3 delete_objects returns HTTP 200 with per-object Errors when a
    # delete is refused (AccessDenied): swallowing that would write
    # _complete over mixed prefix content — the exact corruption the
    # sweep exists to prevent.
    checkpoint = tmp_path / "model"
    checkpoint.mkdir()
    (checkpoint / "model.safetensors").write_bytes(b"w")
    stale_key = "checkpoints/openai_gpt-oss-20b/run-1/model-old-sharding.safetensors"
    client = FakeS3Client(existing_keys=[stale_key], delete_failures={stale_key})

    with pytest.raises(CheckpointUploadError, match="refused to delete stale object"):
        upload_checkpoint(
            checkpoint, "openai/gpt-oss-20b", "run-1", settings=settings(), client=client
        )

    assert client.uploads == []  # marker never written over refused content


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


def test_upload_checkpoint_refuses_trailing_slash_name_before_any_delete(tmp_path):
    # Regression of the round-6 review's destructive repro: with
    # CHECKPOINT_NAME="model-1/" the marker key carried a double slash
    # and never matched, the preflight passed, and the stale sweep
    # deleted the completed model-1 checkpoint INCLUDING its marker —
    # then the fresh run uploaded to unreachable model-1// keys with
    # uploaded=True. The name validation must refuse before any of that.
    checkpoint = tmp_path / "model"
    checkpoint.mkdir()
    (checkpoint / "model.safetensors").write_bytes(b"w")
    completed = [
        "checkpoints/m/model-1/model.safetensors",
        "checkpoints/m/model-1/" + COMPLETE_MARKER,
    ]
    client = FakeS3Client(existing_keys=completed)

    with pytest.raises(CheckpointUploadError, match="invalid checkpoint name"):
        upload_checkpoint(checkpoint, "m", "model-1/", settings=settings(), client=client)

    assert client.deletes == []  # the completed checkpoint is untouched
    assert client.uploads == []
    assert all(key in client.existing_keys for key in completed)


def test_upload_checkpoint_refuses_empty_name_before_any_delete(tmp_path):
    # --output-dir . resolves the name to "": the sweep boundary would
    # become checkpoints/<base>/ and delete EVERY sibling checkpoint of
    # the base model. Also refused before any S3 traffic.
    checkpoint = tmp_path / "model"
    checkpoint.mkdir()
    (checkpoint / "model.safetensors").write_bytes(b"w")
    siblings = [
        "checkpoints/m/run-1/" + COMPLETE_MARKER,
        "checkpoints/m/run-1/model.safetensors",
    ]
    client = FakeS3Client(existing_keys=siblings)

    with pytest.raises(CheckpointUploadError, match="invalid checkpoint name"):
        upload_checkpoint(checkpoint, "m", "", settings=settings(), client=client)

    assert client.deletes == []
    assert client.uploads == []
    assert all(key in client.existing_keys for key in siblings)


# ─── checkpoint download (incremental refresh, GAP-05) ──────────────


def seed_uploaded_checkpoint(client, prefix="checkpoints/m/run-1"):
    """A completed upload: files + marker, contents in ``objects``."""
    keys = [f"{prefix}/model.safetensors", f"{prefix}/nested/tokenizer.json"]
    for key in keys:
        client.existing_keys.add(key)
        client.objects[("noka-artifacts", key)] = key.rsplit("/", 1)[-1] + "-content"
    marker = f"{prefix}/{COMPLETE_MARKER}"
    client.existing_keys.add(marker)
    client.objects[("noka-artifacts", marker)] = ""
    return prefix


def test_download_checkpoint_materializes_files_not_marker(tmp_path):
    client = FakeS3Client()
    seed_uploaded_checkpoint(client)
    staged = download_checkpoint(
        "s3://noka-artifacts/checkpoints/m/run-1",
        tmp_path / "staged",
        settings=settings(),
        client=client,
    )
    assert staged == tmp_path / "staged"
    assert (tmp_path / "staged/model.safetensors").read_text(encoding="utf-8") == (
        "model.safetensors-content"
    )
    # Nested relative paths are preserved (the fake writes through
    # download_file, which mkdirs the parent).
    assert (tmp_path / "staged/nested/tokenizer.json").read_text(encoding="utf-8") == (
        "tokenizer.json-content"
    )
    # The marker is upload bookkeeping, not checkpoint content.
    assert not (tmp_path / "staged/_complete").exists()


def test_download_checkpoint_refuses_partial_upload(tmp_path):
    # Files without the marker are a partial upload (the inverse of the
    # upload's marker-last ordering): training on half a checkpoint
    # would produce garbage weights with a green exit code.
    client = FakeS3Client(existing_keys=["checkpoints/m/run-1/model.safetensors"])
    with pytest.raises(CheckpointDownloadError, match="_complete"):
        download_checkpoint(
            "s3://noka-artifacts/checkpoints/m/run-1",
            tmp_path,
            settings=settings(),
            client=client,
        )
    assert client.downloads == []


def test_download_checkpoint_refuses_absent_prefix(tmp_path):
    # A typo'd URI must fail loudly, not "succeed" with an empty
    # destination that from_pretrained would then reject confusingly.
    client = FakeS3Client()
    with pytest.raises(CheckpointDownloadError, match="wrong URI"):
        download_checkpoint(
            "s3://noka-artifacts/checkpoints/m/nope",
            tmp_path,
            settings=settings(),
            client=client,
        )


def test_download_checkpoint_refuses_marker_only_prefix(tmp_path):
    # Marker but no files: not a checkpoint anyone can train from.
    client = FakeS3Client(existing_keys=["checkpoints/m/run-1/_complete"])
    with pytest.raises(CheckpointDownloadError, match="no files"):
        download_checkpoint(
            "s3://noka-artifacts/checkpoints/m/run-1",
            tmp_path,
            settings=settings(),
            client=client,
        )


def test_download_checkpoint_ignores_sibling_checkpoints(tmp_path):
    # _existing_keys filters at slash boundaries: run-1-v2's files must
    # not leak into run-1's staging dir (nor trip its marker check).
    client = FakeS3Client()
    seed_uploaded_checkpoint(client, prefix="checkpoints/m/run-1")
    seed_uploaded_checkpoint(client, prefix="checkpoints/m/run-1-v2")
    download_checkpoint(
        "s3://noka-artifacts/checkpoints/m/run-1",
        tmp_path / "staged",
        settings=settings(),
        client=client,
    )
    assert (tmp_path / "staged/model.safetensors").exists()
    # The sibling's files share the same relative names, so the exact
    # download list is the discriminator: nothing from run-1-v2.
    downloaded_keys = [key for _, key in client.downloads]
    assert downloaded_keys == [
        "checkpoints/m/run-1/model.safetensors",
        "checkpoints/m/run-1/nested/tokenizer.json",
    ]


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
