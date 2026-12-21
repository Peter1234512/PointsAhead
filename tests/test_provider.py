"""Exercise revision pinning and integrity failures entirely in memory."""

from hashlib import sha256
from io import BytesIO
import json

import pytest

from pointsahead import provider

REV = "ab" * 20
BODY = b"synthetic file bytes"
SHA = sha256(BODY).hexdigest()
TREE = f"{provider.API}/tree/{REV}/game_logs"
URL = f"{provider.BASE}/resolve/{REV}/game_logs/game_logs_2026-27.parquet"
ENTRY = {"path": "game_logs/game_logs_2026-27.parquet", "type": "file", "oid": "a" * 40,
         "size": len(BODY), "lfs": {"oid": SHA, "size": len(BODY)}}


@pytest.fixture
def http(monkeypatch):
    calls = []
    replies = {provider.API: {"sha": REV}, TREE: [ENTRY], URL: BODY}

    def fake_open(url, *, timeout, context):
        assert timeout > 0 and context.check_hostname
        calls.append(url)
        data = replies[url]
        if isinstance(data, Exception):
            raise data
        return BytesIO(data if isinstance(data, bytes) else json.dumps(data).encode())

    monkeypatch.setattr(provider, "urlopen", fake_open)
    return replies, calls


def test_latest_is_resolved_once_and_explicit_revision_skips_head(http):
    replies, calls = http
    pin = provider.resolve_pin()
    assert pin == {"revision": REV, "name": "game_logs_2026-27.parquet", "size": len(BODY),
                   "sha256": SHA, "metadata_url": TREE, "url": URL}
    replies[provider.API] = {"sha": "c" * 40}  # provider advanced during this refresh
    assert provider.download(pin) == BODY
    assert provider.resolve_pin(REV) == pin
    provider.verify_payload(pin, BODY)
    assert calls == [provider.API, TREE, URL, TREE]


@pytest.mark.parametrize("revision", ["main", REV[:7], REV.upper(), "../bad", "", 123])
def test_rejects_mutable_or_invalid_revisions_without_fetching_tree(http, revision):
    replies, calls = http
    with pytest.raises(ValueError, match="revision"):
        provider.resolve_pin(revision)
    replies[provider.API] = {"sha": revision}
    with pytest.raises(ValueError, match="revision"):
        provider.resolve_pin()
    assert calls == [provider.API]


@pytest.mark.parametrize("tree", [
    b"<html>error</html>", {}, [], [ENTRY, ENTRY], [None],
    [{**ENTRY, "type": "directory"}], [{**ENTRY, "path": "other/" + provider.NAME}],
    [{**ENTRY, "lfs": None}], [{**ENTRY, "size": 0}], [{**ENTRY, "size": len(BODY) + 1}],
    [{**ENTRY, "lfs": {"size": len(BODY), "oid": "a" * 40}}],
    [{**ENTRY, "lfs": {"size": len(BODY), "oid": "z" * 64}}],
])
def test_refuses_incomplete_or_ambiguous_metadata(http, tree):
    replies, calls = http
    replies[TREE] = tree
    with pytest.raises(ValueError):
        provider.resolve_pin(REV)
    assert calls == [TREE]


@pytest.mark.parametrize(("payload", "message"), [
    (BODY[:-1], "Size mismatch"), (BODY + b"extra", "Size mismatch"),
    (b"X" * len(BODY), "SHA-256 mismatch"),
])
def test_fresh_and_cached_payloads_receive_identical_checks(http, payload, message):
    replies, calls = http
    replies[URL] = payload
    pin = provider.resolve_pin(REV)
    with pytest.raises(ValueError, match=message):
        provider.download(pin)
    with pytest.raises(ValueError, match=message):
        provider.verify_payload(pin, payload)
    assert calls == [TREE, URL]


def test_rejects_inconsistent_cached_pin_before_request(http):
    _, calls = http
    pin = provider.resolve_pin(REV)
    with pytest.raises(ValueError, match="URLs"):
        provider.download({**pin, "url": URL.replace(REV, "main")})
    assert calls == [TREE]


def test_transport_failure_never_falls_back_to_an_unpinned_download(http):
    replies, calls = http
    replies[URL] = TimeoutError("timed out")
    with pytest.raises(ValueError, match="timed out"):
        provider.download(provider.resolve_pin())
    assert calls == [provider.API, TREE, URL]
