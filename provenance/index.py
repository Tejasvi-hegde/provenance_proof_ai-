"""Search indexes for the soft bindings.

- BinaryIndex: 256-bit PDQ hashes. Vectorised popcount over a packed uint8 matrix
  (exact search, ~1M hashes in tens of ms) with an optional FAISS binary index.
- VectorIndex: SSCD embeddings, exact inner-product search (FAISS if installed,
  otherwise numpy).
Both are rebuildable from the registered assets, so they are a cache, not a source
of truth: nothing in them is trusted for verification.
"""
import numpy as np

from .fingerprint import hamming_many, hex_to_bytes

try:
    import faiss  # type: ignore
except ImportError:  # pragma: no cover
    faiss = None


class BinaryIndex:
    def __init__(self, nbits=256, use_faiss=False):
        self.nbytes = nbits // 8
        self.ids: list[str] = []
        self.codes = np.zeros((0, self.nbytes), dtype=np.uint8)
        self.use_faiss = bool(use_faiss and faiss is not None)
        self._fx = faiss.IndexBinaryFlat(nbits) if self.use_faiss else None

    def __len__(self):
        return len(self.ids)

    def add(self, node_id: str, hex_hash: str):
        self.add_many([node_id], np.stack([hex_to_bytes(hex_hash)]))

    def add_many(self, ids, codes: np.ndarray):
        codes = np.ascontiguousarray(codes, dtype=np.uint8)
        self.ids.extend(ids)
        self.codes = np.concatenate([self.codes, codes]) if len(self.codes) else codes
        if self._fx is not None:
            self._fx.add(codes)

    def search(self, query_hexes, k=5):
        """query_hexes: one hash or a list (e.g. the 8 dihedral variants; the min
        distance over variants is used). Returns [(distance, node_id, variant)]."""
        if isinstance(query_hexes, str):
            query_hexes = [query_hexes]
        if not self.ids:
            return []
        q = np.stack([hex_to_bytes(h) for h in query_hexes])
        k = min(k, len(self.ids))
        if self._fx is not None:
            D, I = self._fx.search(q, k)
            best = {}
            for v in range(len(q)):
                for d, i in zip(D[v], I[v]):
                    if i >= 0 and (i not in best or d < best[i][0]):
                        best[i] = (int(d), v)
            ranked = sorted((d, self.ids[i], v) for i, (d, v) in best.items())
            return ranked[:k]
        dist = np.stack([hamming_many(qq, self.codes) for qq in q])   # (V, N)
        var = dist.argmin(axis=0)
        dmin = dist.min(axis=0)
        top = np.argsort(dmin, kind="stable")[:k]
        return [(int(dmin[i]), self.ids[i], int(var[i])) for i in top]


class VectorIndex:
    def __init__(self, dim=512, use_faiss=True):
        self.dim = dim
        self.ids: list[str] = []
        self.vecs = np.zeros((0, dim), dtype=np.float32)
        self.use_faiss = bool(use_faiss and faiss is not None)
        self._fx = faiss.IndexFlatIP(dim) if self.use_faiss else None

    def __len__(self):
        return len(self.ids)

    def add(self, node_id: str, vec: np.ndarray):
        self.add_many([node_id], vec[None, :])

    def add_many(self, ids, vecs: np.ndarray):
        vecs = np.ascontiguousarray(vecs, dtype=np.float32)
        self.ids.extend(ids)
        self.vecs = np.concatenate([self.vecs, vecs]) if len(self.vecs) else vecs
        if self._fx is not None:
            self._fx.add(vecs)

    def search(self, vec: np.ndarray, k=5):
        """-> [(cosine similarity, node_id)] best first."""
        if not self.ids:
            return []
        k = min(k, len(self.ids))
        if self._fx is not None:
            D, I = self._fx.search(np.ascontiguousarray(vec[None, :], dtype=np.float32), k)
            return [(float(d), self.ids[i]) for d, i in zip(D[0], I[0]) if i >= 0]
        s = self.vecs @ vec
        top = np.argsort(-s, kind="stable")[:k]
        return [(float(s[i]), self.ids[i]) for i in top]

    def get(self, node_id: str):
        try:
            return self.vecs[self.ids.index(node_id)]
        except ValueError:
            return None
