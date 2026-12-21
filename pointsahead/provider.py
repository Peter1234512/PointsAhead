"""Resolve a Hugging Face dataset revision once, then read only immutable URLs."""

from hashlib import sha256
from http.client import HTTPException
import json
import re
from ssl import create_default_context
from urllib.request import urlopen

import certifi

from .sources import BASE, SEASON_TO_DATE

API = BASE.replace("/datasets/", "/api/datasets/")
NAME = f"game_logs_{SEASON_TO_DATE}.parquet"
PATH = f"game_logs/{NAME}"


def _read(url: str, size: int | None = None) -> bytes:
    context = create_default_context()
    context.load_verify_locations(cafile=certifi.where())
    try:
        with urlopen(url, timeout=30, context=context) as response:
            return response.read() if size is None else response.read(size + 1)
    except (OSError, HTTPException) as exc:
        raise ValueError(f"Could not retrieve {url}. Check the connection and revision. {exc}") from exc


def _metadata(url: str):
    try:
        return json.loads(_read(url))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid provider JSON at {url}.") from exc


def _urls(revision: str) -> tuple[str, str]:
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Expected a full, lowercase 40-character provider revision.")
    return f"{API}/tree/{revision}/game_logs", f"{BASE}/resolve/{revision}/{PATH}"


def _validate(pin: dict) -> None:
    """Recheck persisted fields before trusting a cached file or making a request."""
    if not isinstance(pin, dict):
        raise ValueError("Missing provider pin.")
    metadata_url, url = _urls(pin.get("revision"))
    if (pin.get("name"), pin.get("metadata_url"), pin.get("url")) != (NAME, metadata_url, url):
        raise ValueError("The season file and URLs must match the pinned provider revision.")
    if type(pin.get("size")) is not int or pin["size"] <= 0:
        raise ValueError("Missing or invalid provider file size.")
    if not isinstance(pin.get("sha256"), str) or not re.fullmatch(r"[0-9a-f]{64}", pin["sha256"]):
        raise ValueError("Missing or invalid provider LFS SHA-256.")


def resolve_pin(revision: str | None = None) -> dict:
    """Use the LFS content SHA-256. The tree entry's top-level oid identifies a Git object."""
    if revision is None:
        info = _metadata(API)
        revision = info.get("sha") if isinstance(info, dict) else None
    metadata_url, url = _urls(revision)
    tree = _metadata(metadata_url)
    if not isinstance(tree, list) or not all(isinstance(item, dict) for item in tree):
        raise ValueError("Invalid provider file listing.")
    matches = [item for item in tree if item.get("path") == PATH]
    if len(matches) != 1 or matches[0].get("type") != "file":
        raise ValueError(f"Expected exactly one file at {PATH} in revision {revision}.")
    item = matches[0]
    lfs = item.get("lfs")
    if not isinstance(lfs, dict) or type(lfs.get("size")) is not int or lfs["size"] != item.get("size"):
        raise ValueError(f"Missing LFS metadata or inconsistent file size for {NAME}.")
    pin = {"revision": revision, "name": NAME, "url": url, "metadata_url": metadata_url,
           "sha256": lfs.get("oid"), "size": item.get("size")}
    _validate(pin)
    return pin


def verify_payload(pin: dict, payload: bytes) -> None:
    """Check both fresh and cached bytes before any Parquet parsing."""
    _validate(pin)
    if len(payload) != pin["size"]:
        raise ValueError(f"Size mismatch for {NAME}. Expected {pin['size']} bytes, got {len(payload)}.")
    if sha256(payload).hexdigest() != pin["sha256"]:
        raise ValueError(f"SHA-256 mismatch for {NAME} at {pin['revision']}.")


def download(pin: dict) -> bytes:
    _validate(pin)
    payload = _read(pin["url"], pin["size"])
    verify_payload(pin, payload)
    return payload
