"""Append-only, hash-chained forecast log. Each record is stored at log/<as_of>.json."""

import hashlib
import json
from pathlib import Path

PREFIX = "log/"
GENESIS = "0" * 64


def encode(record: dict) -> bytes:
    return json.dumps(record, sort_keys=True, separators=(",", ":")).encode()


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class LocalStore:
    """Log storage backed by a directory. Used by tests."""

    def __init__(self, root):
        self.root = Path(root)

    def keys(self, prefix: str) -> list[str]:
        return sorted(
            p.relative_to(self.root).as_posix() for p in self.root.glob(f"{prefix}*") if p.is_file()
        )

    def get(self, key: str) -> bytes:
        return (self.root / key).read_bytes()

    def put(self, key: str, data: bytes) -> None:
        path = self.root / key
        path.parent.mkdir(parents=True, exist_ok=True)
        # "xb" raises FileExistsError if the file is there
        with open(path, "xb") as f:
            f.write(data)


def head(store) -> bytes | None:
    """Bytes of the newest record, or None while the log is empty."""
    keys = store.keys(PREFIX)
    return store.get(keys[-1]) if keys else None


def append(store, record: dict) -> tuple[str, str]:
    """Write `record` after the current head. Returns (key, sha256 of the bytes written).

    prev_sha256 is the hash of the previous record's exact bytes, so editing or deleting any
    record breaks every link after it.
    """
    prev = head(store)
    if prev is not None and json.loads(prev)["as_of"] >= record["as_of"]:
        raise ValueError(f"record for {record['as_of']} is not newer than the head")
    data = encode({**record, "prev_sha256": sha256(prev) if prev is not None else GENESIS})
    key = f"{PREFIX}{record['as_of']}.json"
    store.put(key, data)
    return key, sha256(data)


def verify(store) -> tuple[int, str]:
    """Check every link from genesis to head. Returns (record count, head sha256)."""
    prev = GENESIS
    keys = store.keys(PREFIX)
    for key in keys:
        data = store.get(key)
        if json.loads(data)["prev_sha256"] != prev:
            raise ValueError(f"hash chain broken at {key}")
        prev = sha256(data)
    return len(keys), prev
