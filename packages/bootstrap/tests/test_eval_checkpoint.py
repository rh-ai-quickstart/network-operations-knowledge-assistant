from unittest.mock import Mock

import pytest
from bootstrap import eval_checkpoint


@pytest.mark.parametrize(
    ("uri", "digest", "message"),
    [
        ("", "", "requires a corpus manifest"),
        ("s3://bucket/corpus.json", "invalid", "requires a corpus manifest"),
        ("https://bucket/corpus.json", "a" * 64, "not an s3:// URI"),
    ],
)
def test_enforce_requires_corpus_manifest_before_reading_checkpoint(
    tmp_path, monkeypatch, capsys, uri, digest, message
):
    candidate = Mock()
    monkeypatch.setattr(eval_checkpoint, "candidate_record", candidate)
    monkeypatch.setattr(eval_checkpoint, "S4Settings", Mock())
    monkeypatch.setattr(eval_checkpoint, "s4_client", Mock())

    assert (
        eval_checkpoint.main(
            [
                "resolve",
                "--run-id",
                "3487f781-174f-4553-a7b5-33b7df2e3c3b",
                "--uri",
                "s3://bucket/checkpoint",
                "--base-model",
                "model",
                "--base-revision",
                "revision",
                "--require-corpus-manifest",
                "--corpus-manifest-uri",
                uri,
                "--corpus-manifest-sha256",
                digest,
                "--output",
                str(tmp_path / "candidate.json"),
            ]
        )
        == 1
    )
    assert message in capsys.readouterr().err
    candidate.assert_not_called()
