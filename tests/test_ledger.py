import json

import pytest

from windsock import ledger


def record(as_of, value=1.0):
    return {"as_of": as_of, "forecasts": {"ewma": value}}


@pytest.fixture
def store(tmp_path):
    s = ledger.LocalStore(tmp_path)
    for day, value in [("2026-01-05", 1.0), ("2026-01-06", 2.0), ("2026-01-07", 3.0)]:
        ledger.append(s, record(day, value))
    return s


def test_prev_sha256_chain(store):
    keys = store.keys(ledger.PREFIX)
    assert json.loads(store.get(keys[0]))["prev_sha256"] == ledger.GENESIS
    for prev, key in zip(keys, keys[1:]):
        assert json.loads(store.get(key))["prev_sha256"] == ledger.sha256(store.get(prev))
    count, head = ledger.verify(store)
    assert count == 3 and head == ledger.sha256(store.get(keys[-1]))


def test_edited_record_breaks_chain(store, tmp_path):
    middle = tmp_path / "log/2026-01-06.json"
    middle.write_bytes(middle.read_bytes().replace(b'"ewma":2.0', b'"ewma":2.5'))
    with pytest.raises(ValueError, match="2026-01-07"):
        ledger.verify(store)


def test_deleted_record_breaks_chain(store, tmp_path):
    (tmp_path / "log/2026-01-06.json").unlink()
    with pytest.raises(ValueError, match="2026-01-07"):
        ledger.verify(store)


def test_no_overwrite_or_out_of_order_append(store):
    with pytest.raises(FileExistsError):
        store.put("log/2026-01-07.json", b"{}")
    with pytest.raises(ValueError, match="not newer"):
        ledger.append(store, record("2026-01-07"))
    with pytest.raises(ValueError, match="not newer"):
        ledger.append(store, record("2026-01-02"))
