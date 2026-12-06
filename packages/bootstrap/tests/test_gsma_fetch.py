"""GSMA fetch unit tests (FakeS3Client + fake HF readers, no network)."""

import pytest
from bootstrap.gsma_fetch import (
    ROWS_BACKOFF_BASE_SECONDS,
    ROWS_MAX_ATTEMPTS,
    GsmaFetchError,
    HfHubReader,
    doc_id,
    fetch_gsma,
    parse_manifest,
    sanitize_doc_id,
    tcc_rows,
)
from bootstrap.s4 import S4Settings

from tests.fake_s3 import FakeS3Client

BUCKET = "test-bucket"

ETSI_MANIFEST = (
    # OK rows, out of order — parse_manifest sorts by path
    b'{"marked_path": "marked/EN/en_300002v010101p/raw.md", "parse_status": "OK"}\n'
    b'{"marked_path": "marked/EN/en_300001v010501p/raw.md", "parse_status": "OK"}\n'
    # skipped: not parsed successfully / not a markdown twin
    b'{"marked_path": "marked/EN/en_300003v010101p/raw.md", "parse_status": "SKIPPED"}\n'
    b'{"marked_path": "original/EN/en_300004v010101p.pdf", "parse_status": "OK"}\n'
)


def make_settings() -> S4Settings:
    return S4Settings(
        endpoint="http://s4-test",
        access_key="key",
        secret_key="secret",
        bucket=BUCKET,
        secure=False,
    )


class FakeHfReader:
    """In-memory double for HfHubReader (manifest + raw.md downloads)."""

    def __init__(self, files: dict[tuple[str, str], bytes]) -> None:
        self.files = files

    def file_bytes(self, dataset_id: str, filename: str) -> bytes:
        return self.files[(dataset_id, filename)]

    def raw_md_paths(self, dataset_id: str, path_prefix: str, limit: int) -> list[str]:
        paths = sorted(path for _, path in self.files if path.startswith(path_prefix))
        return [path for path in paths if path.endswith("/raw.md")][:limit]


class FakeResponse:
    def __init__(self, payload: dict, status_code: int = 200) -> None:
        self._payload = payload
        self.status_code = status_code

    def json(self) -> dict:
        return self._payload


class FakeRowsSession:
    """In-memory double for the datasets-server rows API session."""

    def __init__(self, rows: list[dict]) -> None:
        self.rows = rows
        self.calls: list[dict] = []
        self.headers: list[dict | None] = []

    def get(
        self,
        url: str,
        params: dict | None = None,
        headers: dict | None = None,
        timeout: int | None = None,
    ):
        self.calls.append(dict(params or {}))
        self.headers.append(headers)
        offset = params["offset"]
        page = self.rows[offset : offset + params["length"]]
        payload = {"rows": [{"row": row} for row in page], "num_rows_per_page": params["length"]}
        return FakeResponse(payload)


def etsi_files() -> dict[tuple[str, str], bytes]:
    return {
        ("GSMA/etsi", "manifest.jsonl"): ETSI_MANIFEST,
        ("GSMA/etsi", "marked/EN/en_300001v010501p/raw.md"): b"# en_300001 spec",
        ("GSMA/etsi", "marked/EN/en_300002v010101p/raw.md"): b"# en_300002 spec",
    }


def test_parse_manifest_keeps_ok_raw_md_sorted():
    assert parse_manifest(ETSI_MANIFEST) == [
        "marked/EN/en_300001v010501p/raw.md",
        "marked/EN/en_300002v010101p/raw.md",
    ]


def test_doc_id_is_the_full_directory_path_below_the_mirror_root():
    assert doc_id("marked/EN/en_300001v010501p/raw.md") == "EN__en_300001v010501p"
    assert doc_id("marked/Rel-18/21_series/21101/raw.md") == "Rel-18__21_series__21101"
    # A flat mirror keeps the old leaf-only id.
    assert doc_id("marked/en_300001v010501p/raw.md") == "en_300001v010501p"


def test_doc_id_distinguishes_duplicate_leaf_folder_names():
    """Same leaf under different directories must not collide."""
    assert doc_id("marked/EN/en_300001v010501p/raw.md") != doc_id(
        "marked/FR/en_300001v010501p/raw.md"
    )


def test_doc_id_rejects_a_path_without_a_directory_below_the_root():
    with pytest.raises(GsmaFetchError, match="mirror-root"):
        doc_id("en_300001v010501p/raw.md")


def test_sanitize_doc_id_replaces_key_separators():
    assert sanitize_doc_id("ETSI/TS 124 301") == "ETSI_TS 124 301"
    assert sanitize_doc_id("a/b/c") == "a_b_c"
    assert sanitize_doc_id("RFC8200") == "RFC8200"


def test_fetch_gsma_stores_mirror_documents_under_corpus_prefix():
    client = FakeS3Client()
    client.create_bucket(BUCKET)

    results = fetch_gsma(
        settings=make_settings(),
        sources=["etsi"],
        per_source_limit=5,
        client=client,
        hf=FakeHfReader(etsi_files()),
    )

    assert results == {
        "etsi/EN__en_300001v010501p": "corpus/etsi/EN__en_300001v010501p.md",
        "etsi/EN__en_300002v010101p": "corpus/etsi/EN__en_300002v010101p.md",
    }
    assert client.objects[(BUCKET, "corpus/etsi/EN__en_300001v010501p.md")] == b"# en_300001 spec"


def test_fetch_gsma_respects_the_per_source_limit():
    client = FakeS3Client()
    client.create_bucket(BUCKET)

    results = fetch_gsma(
        settings=make_settings(),
        sources=["etsi"],
        per_source_limit=1,
        client=client,
        hf=FakeHfReader(etsi_files()),
    )

    assert list(results) == ["etsi/EN__en_300001v010501p"]  # manifest order, first only


def test_fetch_gsma_is_idempotent():
    client = FakeS3Client()
    client.create_bucket(BUCKET)
    hf = FakeHfReader(etsi_files())

    fetch_gsma(settings=make_settings(), sources=["etsi"], client=client, hf=hf)
    fetch_gsma(settings=make_settings(), sources=["etsi"], client=client, hf=hf)

    assert len(client.put_calls) == 2  # unchanged documents are not re-stored


def test_fetch_gsma_enumerates_the_tree_when_no_manifest(monkeypatch):
    # Non-default release: proves the env var is actually read.
    monkeypatch.setenv("GSMA_3GPP_RELEASE", "Rel-18")
    files = {
        ("GSMA/3GPP", "marked/Rel-18/21_series/21101/raw.md"): b"# spec 21101",
        ("GSMA/3GPP", "marked/Rel-18/21_series/21102/raw.md"): b"# spec 21102",
    }
    client = FakeS3Client()
    client.create_bucket(BUCKET)

    results = fetch_gsma(
        settings=make_settings(),
        sources=["3gpp"],
        per_source_limit=1,
        client=client,
        hf=FakeHfReader(files),
    )

    assert results == {"3gpp/Rel-18__21_series__21101": "corpus/3gpp/Rel-18__21_series__21101.md"}
    assert client.objects[(BUCKET, "corpus/3gpp/Rel-18__21_series__21101.md")] == b"# spec 21101"


def test_fetch_gsma_stores_tcc_rows():
    rows = [
        {"identifier": "RFC8202", "text": "### 9.2 Informative References"},
        {"identifier": "RFC8200", "text": "# RFC8200 text"},
    ]
    session = FakeRowsSession(rows)
    client = FakeS3Client()
    client.create_bucket(BUCKET)

    results = fetch_gsma(
        settings=make_settings(),
        sources=["tcc"],
        per_source_limit=2,
        client=client,
        hf=FakeHfReader({}),
        session=session,
    )

    assert results == {
        "tcc/RFC8202": "corpus/tcc/RFC8202.md",
        "tcc/RFC8200": "corpus/tcc/RFC8200.md",
    }
    assert client.objects[(BUCKET, "corpus/tcc/RFC8202.md")] == b"### 9.2 Informative References"


def test_tcc_rows_paginates_and_caps_at_the_limit():
    rows = [{"identifier": f"row-{index}", "text": "text"} for index in range(150)]
    session = FakeRowsSession(rows)

    fetched = tcc_rows(120, session=session)

    assert len(fetched) == 120
    assert [call["offset"] for call in session.calls] == [0, 100]


def test_tcc_rows_raises_on_api_error():
    class ErrorSession:
        def get(self, url, params=None, headers=None, timeout=None):
            return FakeResponse({}, status_code=503)

    with pytest.raises(GsmaFetchError, match="503"):
        tcc_rows(5, session=ErrorSession())


def test_fetch_gsma_rejects_unknown_sources():
    with pytest.raises(GsmaFetchError, match="unknown GSMA source 'nope'"):
        fetch_gsma(
            settings=make_settings(),
            sources=["nope"],
            client=FakeS3Client(),
            hf=FakeHfReader({}),
        )


class FakeTreeEntry:
    def __init__(self, path: str) -> None:
        self.path = path


class FakeTreeApi:
    """Double for HfApi.list_repo_tree returning a fixed entry list."""

    def __init__(self, paths: list[str]) -> None:
        self.paths = paths

    def list_repo_tree(self, dataset_id, repo_type, path_in_repo, recursive):
        return [FakeTreeEntry(path) for path in self.paths]


def test_raw_md_paths_respects_a_zero_limit():
    reader = HfHubReader(api=FakeTreeApi(["marked/Rel-19/21_series/21101/raw.md"]))

    assert reader.raw_md_paths("GSMA/3GPP", "marked/Rel-19/", 0) == []


def test_raw_md_paths_returns_at_most_the_limit():
    reader = HfHubReader(
        api=FakeTreeApi(
            [
                "marked/Rel-19/21_series/21101/raw.md",
                "marked/Rel-19/21_series/21102/raw.md",
                "marked/Rel-19/21_series/21103/raw.md",
            ]
        )
    )

    assert reader.raw_md_paths("GSMA/3GPP", "marked/Rel-19/", 2) == [
        "marked/Rel-19/21_series/21101/raw.md",
        "marked/Rel-19/21_series/21102/raw.md",
    ]


def test_fetch_gsma_with_zero_limit_fetches_nothing():
    client = FakeS3Client()
    client.create_bucket(BUCKET)

    results = fetch_gsma(
        settings=make_settings(),
        sources=["etsi", "3gpp"],
        per_source_limit=0,
        client=client,
        hf=FakeHfReader(etsi_files()),
    )

    assert results == {}
    assert client.put_calls == []


def test_fetch_gsma_rejects_an_empty_source_list():
    with pytest.raises(GsmaFetchError, match="no GSMA sources"):
        fetch_gsma(
            settings=make_settings(),
            sources=[],
            client=FakeS3Client(),
            hf=FakeHfReader({}),
        )


def test_fetch_gsma_rejects_an_empty_gsma_sources_env(monkeypatch):
    monkeypatch.setenv("GSMA_SOURCES", "")

    with pytest.raises(GsmaFetchError, match="no GSMA sources"):
        fetch_gsma(
            settings=make_settings(),
            client=FakeS3Client(),
            hf=FakeHfReader({}),
        )


def test_fetch_gsma_rejects_a_negative_per_source_limit():
    with pytest.raises(GsmaFetchError, match="per-source limit"):
        fetch_gsma(
            settings=make_settings(),
            sources=["etsi"],
            per_source_limit=-1,
            client=FakeS3Client(),
            hf=FakeHfReader(etsi_files()),
        )


SHARED_LEAF_MANIFEST = (
    b'{"marked_path": "marked/EN/en_300001v010501p/raw.md", "parse_status": "OK"}\n'
    b'{"marked_path": "marked/FR/en_300001v010501p/raw.md", "parse_status": "OK"}\n'
)


def test_fetch_gsma_stores_duplicate_leaf_names_as_distinct_documents():
    """Two documents sharing a leaf folder name must both be stored.

    The old leaf-only doc id made them one S3 key, and the second
    silently overwrote the first.
    """
    files = {
        ("GSMA/etsi", "manifest.jsonl"): SHARED_LEAF_MANIFEST,
        ("GSMA/etsi", "marked/EN/en_300001v010501p/raw.md"): b"# EN spec",
        ("GSMA/etsi", "marked/FR/en_300001v010501p/raw.md"): b"# FR spec",
    }
    client = FakeS3Client()
    client.create_bucket(BUCKET)

    results = fetch_gsma(
        settings=make_settings(),
        sources=["etsi"],
        client=client,
        hf=FakeHfReader(files),
    )

    assert results == {
        "etsi/EN__en_300001v010501p": "corpus/etsi/EN__en_300001v010501p.md",
        "etsi/FR__en_300001v010501p": "corpus/etsi/FR__en_300001v010501p.md",
    }
    assert client.objects[(BUCKET, "corpus/etsi/EN__en_300001v010501p.md")] == b"# EN spec"
    assert client.objects[(BUCKET, "corpus/etsi/FR__en_300001v010501p.md")] == b"# FR spec"


def test_fetch_gsma_rejects_duplicate_tcc_identifiers():
    rows = [
        {"identifier": "RFC8200", "text": "first"},
        {"identifier": "RFC8200", "text": "second"},
    ]
    client = FakeS3Client()
    client.create_bucket(BUCKET)

    with pytest.raises(GsmaFetchError, match="duplicate document id 'RFC8200'"):
        fetch_gsma(
            settings=make_settings(),
            sources=["tcc"],
            client=client,
            hf=FakeHfReader({}),
            session=FakeRowsSession(rows),
        )


def test_tcc_rows_raises_on_a_malformed_payload():
    class MalformedSession:
        def get(self, url, params=None, headers=None, timeout=None):
            return FakeResponse({"unexpected": []})  # 200 without "rows"

    with pytest.raises(GsmaFetchError, match="malformed payload"):
        tcc_rows(5, session=MalformedSession())


def test_fetch_gsma_rejects_a_mirror_yielding_no_documents():
    """A zero-document mirror fetch must fail loudly, not exit 0."""
    # Everything filtered out of the manifest (e.g. schema drift).
    manifest = b'{"marked_path": "marked/EN/en_x/raw.md", "parse_status": "SKIPPED"}\n'
    files = {("GSMA/etsi", "manifest.jsonl"): manifest}
    client = FakeS3Client()
    client.create_bucket(BUCKET)

    with pytest.raises(GsmaFetchError, match="source 'etsi' yielded 0 documents"):
        fetch_gsma(
            settings=make_settings(),
            sources=["etsi"],
            per_source_limit=5,
            client=client,
            hf=FakeHfReader(files),
        )

    assert client.put_calls == []


def test_fetch_gsma_rejects_an_empty_tcc_first_page():
    """A TCC rows API returning an empty first page must fail loudly."""
    client = FakeS3Client()
    client.create_bucket(BUCKET)

    with pytest.raises(GsmaFetchError, match="source 'tcc' yielded 0 documents"):
        fetch_gsma(
            settings=make_settings(),
            sources=["tcc"],
            per_source_limit=5,
            client=client,
            hf=FakeHfReader({}),
            session=FakeRowsSession([]),
        )

    assert client.put_calls == []


def test_fetch_gsma_allows_a_zero_limit_to_yield_nothing():
    """limit=0 is the blessed empty fetch — unlike a zero-document drift."""
    client = FakeS3Client()
    client.create_bucket(BUCKET)

    results = fetch_gsma(
        settings=make_settings(),
        sources=["tcc"],
        per_source_limit=0,
        client=client,
        hf=FakeHfReader({}),
        session=FakeRowsSession([]),
    )

    assert results == {}


def test_store_documents_warns_on_empty_content(caplog):
    """An empty document parses to zero chunks — say so instead of hiding it."""
    rows = [{"identifier": "empty-doc", "text": ""}]
    client = FakeS3Client()
    client.create_bucket(BUCKET)

    with caplog.at_level("WARNING", logger="bootstrap.gsma_fetch"):
        fetch_gsma(
            settings=make_settings(),
            sources=["tcc"],
            per_source_limit=1,
            client=client,
            hf=FakeHfReader({}),
            session=FakeRowsSession(rows),
        )

    assert "document tcc/empty-doc is empty" in caplog.text


class ShortPageRowsSession(FakeRowsSession):
    """Serves capped-size pages while reporting the requested page size."""

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls.append(dict(params or {}))
        offset = params["offset"]
        page = self.rows[offset : offset + 2]  # short page regardless of length
        payload = {"rows": [{"row": row} for row in page], "num_rows_per_page": params["length"]}
        return FakeResponse(payload)


def test_tcc_rows_offsets_follow_rows_actually_returned():
    """A short page must advance the offset by its own length — the
    server-declared page size is only correct for full pages, and using
    it would silently skip the unreturned rows."""
    rows = [{"identifier": f"row-{index}", "text": "text"} for index in range(6)]
    session = ShortPageRowsSession(rows)

    fetched = tcc_rows(6, session=session)

    assert [row["identifier"] for row in fetched] == [f"row-{i}" for i in range(6)]
    assert [call["offset"] for call in session.calls] == [0, 2, 4]


def test_tcc_rows_raises_on_non_json_200():
    """A proxy error page served with HTTP 200 must not read as end-of-data."""

    class ProxyErrorPageSession:
        def get(self, url, params=None, headers=None, timeout=None):
            class Response:
                status_code = 200

                def json(self):
                    import requests

                    raise requests.JSONDecodeError("Expecting value", "<html>proxy error", 0)

            return Response()

    with pytest.raises(GsmaFetchError, match="non-JSON"):
        tcc_rows(5, session=ProxyErrorPageSession())


def test_tcc_rows_raises_when_items_miss_the_row_key():
    class SchemaDriftSession:
        def get(self, url, params=None, headers=None, timeout=None):
            return FakeResponse({"rows": [{"record": {}}], "num_rows_per_page": 100})

    with pytest.raises(GsmaFetchError, match="missing 'row'"):
        tcc_rows(5, session=SchemaDriftSession())


def test_fetch_gsma_rejects_a_non_numeric_per_source_env(monkeypatch):
    """The chart pipes corpus.gsma.perSource through | quote — a blank or
    non-numeric value must fail as a config error, not a ValueError."""
    monkeypatch.setenv("GSMA_PER_SOURCE", "")

    with pytest.raises(GsmaFetchError, match="GSMA_PER_SOURCE"):
        fetch_gsma(settings=make_settings(), sources=["etsi"])


def test_fetch_tcc_raises_when_a_row_misses_identifier():
    session = FakeRowsSession([{"id": "RFC8200", "text": "text"}])
    client = FakeS3Client()
    client.create_bucket(BUCKET)

    with pytest.raises(GsmaFetchError, match="missing 'identifier'"):
        fetch_gsma(
            settings=make_settings(),
            sources=["tcc"],
            per_source_limit=1,
            client=client,
            session=session,
        )


def test_fetch_tcc_sanitizes_slashes_in_identifiers():
    """A '/' in an identifier would nest the object and break the flat
    corpus/<source>/<doc-id>.md layout."""
    rows = [{"identifier": "ETSI/TS 124 301", "text": "# spec text"}]
    session = FakeRowsSession(rows)
    client = FakeS3Client()
    client.create_bucket(BUCKET)

    results = fetch_gsma(
        settings=make_settings(),
        sources=["tcc"],
        per_source_limit=1,
        client=client,
        session=session,
    )

    assert results == {"tcc/ETSI_TS 124 301": "corpus/tcc/ETSI_TS 124 301.md"}
    assert client.objects[(BUCKET, "corpus/tcc/ETSI_TS 124 301.md")] == b"# spec text"


def test_fetch_tcc_rejects_identifiers_colliding_after_sanitization():
    """``a/b`` and ``a_b`` sanitize to one key — must fail loudly, not
    silently overwrite."""
    rows = [
        {"identifier": "a/b", "text": "first"},
        {"identifier": "a_b", "text": "second"},
    ]
    client = FakeS3Client()
    client.create_bucket(BUCKET)

    with pytest.raises(GsmaFetchError, match="duplicate document id 'a_b'"):
        fetch_gsma(
            settings=make_settings(),
            sources=["tcc"],
            per_source_limit=2,
            client=client,
            session=FakeRowsSession(rows),
        )


def test_tcc_rows_sends_a_bearer_header_when_hf_token_is_set(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_secret_token")
    session = FakeRowsSession([{"identifier": "RFC8200", "text": "text"}])

    tcc_rows(1, session=session)

    assert session.headers == [{"Authorization": "Bearer hf_secret_token"}]


def test_tcc_rows_accepts_an_explicit_token_over_the_environment(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "from-env")
    session = FakeRowsSession([{"identifier": "RFC8200", "text": "text"}])

    tcc_rows(1, session=session, token="explicit-token")

    assert session.headers == [{"Authorization": "Bearer explicit-token"}]


def test_tcc_rows_is_anonymous_without_hf_token(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    session = FakeRowsSession([{"identifier": "RFC8200", "text": "text"}])

    tcc_rows(1, session=session)

    assert session.headers == [None]


def test_tcc_rows_treats_an_empty_hf_token_as_unset(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "")
    session = FakeRowsSession([{"identifier": "RFC8200", "text": "text"}])

    tcc_rows(1, session=session)

    assert session.headers == [None]


class RateLimitedThenOkSession(FakeRowsSession):
    """Serves HTTP 429 for the first ``rate_limited`` calls, then real pages."""

    def __init__(self, rows: list[dict], rate_limited: int) -> None:
        super().__init__(rows)
        self.remaining_429 = rate_limited
        self.attempts = 0

    def get(self, url, params=None, headers=None, timeout=None):
        self.attempts += 1
        if self.remaining_429 > 0:
            self.remaining_429 -= 1
            return FakeResponse({}, status_code=429)
        return super().get(url, params=params, headers=headers, timeout=timeout)


def test_tcc_rows_retries_429_with_exponential_backoff(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    rows = [{"identifier": f"row-{index}", "text": "text"} for index in range(3)]
    session = RateLimitedThenOkSession(rows, rate_limited=2)
    delays: list[float] = []

    fetched = tcc_rows(3, session=session, sleep=delays.append)

    assert [row["identifier"] for row in fetched] == ["row-0", "row-1", "row-2"]
    assert session.attempts == 3  # two rate-limited attempts, then success
    assert delays == [ROWS_BACKOFF_BASE_SECONDS, ROWS_BACKOFF_BASE_SECONDS * 2]


def test_tcc_rows_raises_when_429_persists(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    delays: list[float] = []

    with pytest.raises(GsmaFetchError, match="kept returning 429"):
        tcc_rows(3, session=RateLimitedThenOkSession([], rate_limited=99), sleep=delays.append)

    assert len(delays) == ROWS_MAX_ATTEMPTS - 1
    assert delays == [
        ROWS_BACKOFF_BASE_SECONDS * 2**index for index in range(ROWS_MAX_ATTEMPTS - 1)
    ]
