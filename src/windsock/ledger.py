"""Append-only, hash-chained forecast log. Each record is stored at log/<as_of>.json.

Verify a deployed log with: python -m windsock.ledger --bucket <bucket>
"""

import argparse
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
    """Same interface as S3Store, backed by a directory. Used by tests and local runs."""

    def __init__(self, root):
        self.root = Path(root)

    def keys(self, prefix: str) -> list[str]:
        return sorted(
            p.relative_to(self.root).as_posix() for p in self.root.glob(f"{prefix}*") if p.is_file()
        )

    def get(self, key: str) -> bytes:
        return (self.root / key).read_bytes()

    def put(self, key: str, data: bytes, overwrite: bool = False) -> None:
        path = self.root / key
        path.parent.mkdir(parents=True, exist_ok=True)
        # "xb" raises FileExistsError if the file is there, like S3Store.put
        with open(path, "wb" if overwrite else "xb") as f:
            f.write(data)


class S3Store:
    def __init__(self, bucket: str):
        import boto3

        self.bucket = bucket
        self.s3 = boto3.client("s3")

    def keys(self, prefix: str) -> list[str]:
        pages = self.s3.get_paginator("list_objects_v2").paginate(Bucket=self.bucket, Prefix=prefix)
        return sorted(obj["Key"] for page in pages for obj in page.get("Contents", []))

    def get(self, key: str) -> bytes:
        return self.s3.get_object(Bucket=self.bucket, Key=key)["Body"].read()

    def put(self, key: str, data: bytes, overwrite: bool = False) -> None:
        from botocore.exceptions import ClientError

        # If-None-Match: * makes S3 refuse to replace an existing key. The bucket policy in
        # template.yaml also denies unconditional writes and any deletes under log/.
        condition = {} if overwrite else {"IfNoneMatch": "*"}
        try:
            self.s3.put_object(
                Bucket=self.bucket, Key=key, Body=data, ContentType="application/json", **condition
            )
        except ClientError as err:
            code = err.response["Error"]["Code"]
            if code in ("PreconditionFailed", "ConditionalRequestConflict"):
                raise FileExistsError(key) from err
            raise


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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verify the forecast log's hash chain.")
    where = parser.add_mutually_exclusive_group(required=True)
    where.add_argument("--bucket", help="S3 bucket holding the log")
    where.add_argument("--dir", help="local directory holding the log")
    args = parser.parse_args()
    count, head_sha = verify(S3Store(args.bucket) if args.bucket else LocalStore(args.dir))
    print(f"OK: {count} records, head {head_sha}")
