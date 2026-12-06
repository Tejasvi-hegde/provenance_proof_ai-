"""Append-only transparency log (Merkle tree, RFC 9162 / Certificate Transparency).

Why: signatures alone cannot stop whoever runs the registry from deleting entries,
reordering history or back-dating a forged lineage. Every registration is appended
to a Merkle tree; the log operator signs the tree head (size, root hash, time).
- An inclusion proof shows an entry is in the tree that the signed head commits to.
- A consistency proof shows a newer head extends an older one (nothing was rewritten).
Auditors who keep any earlier signed tree head can detect a rewritten history.
The log also provides the trusted time of each registration: the creator's own
`claimed_time` is not trusted.
"""
import hashlib
import json
import time
from pathlib import Path

from .crypto import Identity, canonical, verify_signature
from .trust import atomic_write


def _h(b: bytes) -> bytes:
    return hashlib.sha256(b).digest()


def leaf_hash(data: bytes) -> bytes:
    return _h(b"\x00" + data)


def node_hash(left: bytes, right: bytes) -> bytes:
    return _h(b"\x01" + left + right)


def _split(n: int) -> int:
    """Largest power of two strictly smaller than n (n >= 2)."""
    k = 1
    while k * 2 < n:
        k *= 2
    return k


class MerkleTree:
    def __init__(self, leaf_hashes=None):
        self.leaves: list[bytes] = list(leaf_hashes or [])
        self._cache: dict[tuple[int, int], bytes] = {}

    def append(self, lh: bytes):
        self.leaves.append(lh)

    def mth(self, lo: int, hi: int) -> bytes:
        """Merkle tree hash of leaves[lo:hi]. Sub-ranges never change (append-only),
        so they are cached forever."""
        n = hi - lo
        if n == 0:
            return _h(b"")
        if n == 1:
            return self.leaves[lo]
        key = (lo, hi)
        if key not in self._cache:
            k = _split(n)
            self._cache[key] = node_hash(self.mth(lo, lo + k), self.mth(lo + k, hi))
        return self._cache[key]

    def root(self, size: int | None = None) -> bytes:
        return self.mth(0, len(self.leaves) if size is None else size)

    def inclusion_proof(self, index: int, size: int) -> list[bytes]:
        def path(m, lo, hi):
            n = hi - lo
            if n <= 1:
                return []
            k = _split(n)
            if m < k:
                return path(m, lo, lo + k) + [self.mth(lo + k, hi)]
            return path(m - k, lo + k, hi) + [self.mth(lo, lo + k)]
        if not 0 <= index < size <= len(self.leaves):
            raise IndexError("index outside tree")
        return path(index, 0, size)

    def consistency_proof(self, old: int, new: int) -> list[bytes]:
        def sub(m, lo, hi, b):
            n = hi - lo
            if m == n:
                return [] if b else [self.mth(lo, hi)]
            k = _split(n)
            if m <= k:
                return sub(m, lo, lo + k, b) + [self.mth(lo + k, hi)]
            return sub(m - k, lo + k, hi, False) + [self.mth(lo, lo + k)]
        if not 0 < old <= new <= len(self.leaves):
            raise IndexError("bad sizes")
        return sub(old, 0, new, True)


def verify_inclusion(lh: bytes, index: int, size: int, proof: list[bytes], root: bytes) -> bool:
    """RFC 9162 section 2.1.3.2."""
    if index >= size:
        return False
    fn, sn, r = index, size - 1, lh
    for p in proof:
        if sn == 0:
            return False
        if fn & 1 or fn == sn:
            r = node_hash(p, r)
            if not fn & 1:
                while not fn & 1 and fn != 0:
                    fn >>= 1
                    sn >>= 1
        else:
            r = node_hash(r, p)
        fn >>= 1
        sn >>= 1
    return sn == 0 and r == root


def verify_consistency(old: int, new: int, old_root: bytes, new_root: bytes,
                       proof: list[bytes]) -> bool:
    """RFC 9162 section 2.1.4.2."""
    if old == new:
        return not proof and old_root == new_root
    if old == 0 or old > new or not proof:
        return False
    if old & (old - 1) == 0:              # old is an exact power of two
        proof = [old_root] + list(proof)
    fn, sn = old - 1, new - 1
    while fn & 1:
        fn >>= 1
        sn >>= 1
    fr = sr = proof[0]
    for c in proof[1:]:
        if sn == 0:
            return False
        if fn & 1 or fn == sn:
            fr = node_hash(c, fr)
            sr = node_hash(c, sr)
            if not fn & 1:
                while not fn & 1 and fn != 0:
                    fn >>= 1
                    sn >>= 1
        else:
            sr = node_hash(sr, c)
        fn >>= 1
        sn >>= 1
    return fr == old_root and sr == new_root and sn == 0


class TransparencyLog:
    """Persistent log of registry entries + signed tree heads (STHs)."""

    def __init__(self, path, log_key_hex: str):
        self.path = Path(path)
        self.log_key = log_key_hex          # pinned public key of the log operator
        self.entries: list[dict] = []       # {"index", "node_id", "log_time", "attestation"}
        self.heads: list[dict] = []         # history of signed tree heads
        if self.path.exists():
            d = json.loads(self.path.read_text(encoding="utf-8"))
            self.entries, self.heads = d["entries"], d["heads"]
        self.tree = MerkleTree(leaf_hash(canonical(e)) for e in self.entries)
        self.by_node = {e["node_id"]: e["index"] for e in self.entries}

    def save(self):
        atomic_write(self.path, json.dumps({"entries": self.entries, "heads": self.heads}, indent=1))

    def append(self, operator: Identity, node_id: str, attestation: dict | None = None) -> dict:
        if operator.public_hex != self.log_key:
            raise PermissionError("not the log operator")
        if node_id in self.by_node:
            raise ValueError("already logged")
        entry = {"index": len(self.entries), "node_id": node_id,
                 "log_time": int(time.time()), "attestation": attestation or {}}
        self.entries.append(entry)
        self.tree.append(leaf_hash(canonical(entry)))
        self.by_node[node_id] = entry["index"]
        self._sign_head(operator)
        self.save()
        return entry

    def _sign_head(self, operator: Identity):
        body = {"tree_size": len(self.entries), "root_hash": self.tree.root().hex(),
                "timestamp": int(time.time())}
        self.heads.append({"body": body, "signature": operator.sign(canonical(body))})

    # ------------------------------------------------------------------ verify
    def head(self) -> dict | None:
        return self.heads[-1] if self.heads else None

    def verify_head(self, sth: dict) -> bool:
        return verify_signature(self.log_key, canonical(sth["body"]), sth["signature"])

    def entry(self, node_id: str) -> dict | None:
        i = self.by_node.get(node_id)
        return None if i is None else self.entries[i]

    def prove(self, node_id: str) -> dict:
        """Inclusion proof of a node against the latest signed tree head."""
        e, sth = self.entry(node_id), self.head()
        size = sth["body"]["tree_size"]
        return {"entry": e, "sth": sth,
                "proof": [p.hex() for p in self.tree.inclusion_proof(e["index"], size)]}

    def check(self, node_id: str) -> tuple[bool, str, dict | None]:
        """Verify that node_id is in the log under a validly signed head.
        Recomputes the root from the stored entries, so editing any logged entry
        (or rewriting history) makes this fail."""
        e, sth = self.entry(node_id), self.head()
        if e is None or sth is None:
            return False, "not in the transparency log", None
        if not self.verify_head(sth):
            return False, "tree head signature invalid", e
        size, root = sth["body"]["tree_size"], bytes.fromhex(sth["body"]["root_hash"])
        if size > len(self.entries):
            return False, "signed tree head covers more entries than the log has (entries deleted)", e
        if e["index"] >= size:
            return False, "entry is newer than the signed tree head", e
        proof = self.tree.inclusion_proof(e["index"], size)
        if not verify_inclusion(leaf_hash(canonical(e)), e["index"], size, proof, root):
            return False, "inclusion proof failed (log entry altered)", e
        return True, f"logged #{e['index']} at {e['log_time']}", e

    def audit(self) -> tuple[bool, str]:
        """Check every historical signed head is consistent with the current tree
        (what an independent auditor / monitor would do)."""
        for sth in self.heads:
            b = sth["body"]
            if not self.verify_head(sth):
                return False, f"bad signature on tree head of size {b['tree_size']}"
            if b["tree_size"] > len(self.entries):
                return False, "a signed head is larger than the log (entries deleted)"
            if self.tree.root(b["tree_size"]).hex() != b["root_hash"]:
                return False, f"history rewritten: head of size {b['tree_size']} no longer matches"
        return True, f"{len(self.heads)} signed heads consistent"
