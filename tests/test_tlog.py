import json

import pytest

from provenance.crypto import Identity
from provenance.tlog import (MerkleTree, TransparencyLog, leaf_hash, verify_consistency,
                             verify_inclusion)


def test_inclusion_and_consistency_proofs_exhaustive():
    t = MerkleTree([leaf_hash(bytes([i])) for i in range(33)])
    for n in range(1, 34):
        root = t.root(n)
        for i in range(n):
            p = t.inclusion_proof(i, n)
            assert verify_inclusion(t.leaves[i], i, n, p, root)
            assert not verify_inclusion(leaf_hash(b"evil"), i, n, p, root)
        for m in range(1, n + 1):
            p = t.consistency_proof(m, n)
            assert verify_consistency(m, n, t.root(m), root, p)
            if m < n:
                assert not verify_consistency(m, n, leaf_hash(b"x"), root, p)


def test_known_answer_empty_and_single():
    import hashlib
    assert MerkleTree().root(0) == hashlib.sha256(b"").digest()       # RFC 9162
    assert MerkleTree([leaf_hash(b"a")]).root() == hashlib.sha256(b"\x00a").digest()


@pytest.fixture
def log(tmp_path):
    op = Identity.ephemeral("Log")
    lg = TransparencyLog(tmp_path / "log.json", op.public_hex)
    for i in range(7):
        lg.append(op, f"node{i}")
    return op, lg, tmp_path / "log.json"


def test_entries_verify(log):
    _, lg, _ = log
    assert all(lg.check(f"node{i}")[0] for i in range(7))
    assert lg.audit()[0]


def test_only_operator_can_append(log):
    _, lg, _ = log
    with pytest.raises(PermissionError):
        lg.append(Identity.ephemeral("Mallory"), "x")


def test_editing_an_entry_is_detected(log):
    _, lg, path = log
    d = json.loads(path.read_text())
    d["entries"][3]["log_time"] -= 10_000          # back-date an entry
    path.write_text(json.dumps(d))
    lg2 = TransparencyLog(path, lg.log_key)
    ok, why, _ = lg2.check("node3")
    assert not ok and "inclusion" in why
    assert not lg2.audit()[0]


def test_deleting_history_is_detected(log):
    _, lg, path = log
    d = json.loads(path.read_text())
    del d["entries"][2]                            # silently drop an entry
    for i, e in enumerate(d["entries"]):
        e["index"] = i
    path.write_text(json.dumps(d))
    lg2 = TransparencyLog(path, lg.log_key)
    assert not lg2.audit()[0]
    ok, why, _ = lg2.check("node5")            # must report, not crash
    assert not ok and "deleted" in why


def test_resigned_history_by_other_key_is_detected(log):
    _, lg, path = log
    mallory = Identity.ephemeral("Mallory")
    fake = TransparencyLog(path.with_name("fake.json"), mallory.public_hex)
    for i in range(7):
        fake.append(mallory, f"node{i}")
    fake.log_key = lg.log_key                      # verifier pins the real log key
    assert not fake.check("node0")[0]
    assert not fake.audit()[0]
