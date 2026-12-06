"""Hash-linked provenance DAG (Merkle-DAG style) + retrieval.

Every asset is a node. node_id = SHA-256(canonical manifest), and the manifest
contains the parent's node_id, so changing any ancestor changes every
descendant's id (tamper evidence). Each manifest is Ed25519-signed.
"""
import io
import json
import time
from pathlib import Path

from PIL import Image

from .crypto import Identity, canonical, verify_signature
from .fingerprint import hamming, phash, sha256_bytes

MATCH_THRESHOLD = 90   # bits out of 256 (see evaluate.py for the tuning)


def png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "PNG")
    return buf.getvalue()


class Registry:
    def __init__(self, root):
        self.root = Path(root)
        self.assets = self.root / "assets"
        self.assets.mkdir(parents=True, exist_ok=True)
        self.db_path = self.root / "registry.json"
        self.nodes: dict[str, dict] = {}
        if self.db_path.exists():
            self.nodes = json.loads(self.db_path.read_text())

    def save(self):
        self.db_path.write_text(json.dumps(self.nodes, indent=1))

    # ---------------------------------------------------------------- write
    def register(self, img: Image.Image, creator: Identity, tool: str,
                 parent_id: str | None = None, note: str = "") -> str:
        if parent_id is not None and parent_id not in self.nodes:
            raise KeyError("unknown parent")
        data = png_bytes(img)
        manifest = {
            "content_sha256": sha256_bytes(data),
            "phash": phash(img),
            "parent": parent_id,
            "creator": creator.name,
            "public_key": creator.public_hex,
            "tool": tool,
            "note": note,
            "timestamp": int(time.time()),
        }
        payload = canonical(manifest)
        node_id = sha256_bytes(payload)
        (self.assets / f"{node_id}.png").write_bytes(data)
        self.nodes[node_id] = {"manifest": manifest,
                               "signature": creator.sign(payload)}
        self.save()
        return node_id

    # ----------------------------------------------------------------- read
    def children(self, node_id: str):
        return [n for n, v in self.nodes.items()
                if v["manifest"]["parent"] == node_id]

    def roots(self):
        return [n for n, v in self.nodes.items() if v["manifest"]["parent"] is None]

    def image(self, node_id: str) -> Image.Image:
        return Image.open(self.assets / f"{node_id}.png").convert("RGB")

    def chain(self, node_id: str):
        """node -> ... -> root (list of ids)."""
        out, cur = [], node_id
        while cur is not None:
            out.append(cur)
            cur = self.nodes[cur]["manifest"]["parent"] if cur in self.nodes else None
        return out

    def verify_chain(self, node_id: str):
        """Cryptographically verify a node and all of its ancestors.

        Returns (ok, [per-node report dicts]), child first."""
        report, ok = [], True
        cur = node_id
        while cur is not None:
            rec = self.nodes.get(cur)
            if rec is None:
                report.append({"node": cur, "ok": False, "why": "missing node"})
                return False, report
            m, why = rec["manifest"], []
            payload = canonical(m)
            if sha256_bytes(payload) != cur:
                why.append("manifest hash mismatch (record was altered)")
            if not verify_signature(m["public_key"], payload, rec["signature"]):
                why.append("bad signature")
            f = self.assets / f"{cur}.png"
            if not f.exists() or sha256_bytes(f.read_bytes()) != m["content_sha256"]:
                why.append("stored image does not match its hash")
            report.append({"node": cur, "creator": m["creator"], "tool": m["tool"],
                           "ok": not why, "why": "; ".join(why) or "valid"})
            ok &= not why
            cur = m["parent"]
        return ok, report

    # ------------------------------------------------------------ retrieval
    def nearest(self, img: Image.Image, k: int = 3):
        """k closest registered nodes by perceptual-hash Hamming distance."""
        h = phash(img)
        ranked = sorted((hamming(h, v["manifest"]["phash"]), n)
                        for n, v in self.nodes.items())
        return ranked[:k]

    def identify(self, img: Image.Image):
        """Verify an arbitrary (possibly metadata-stripped / modified) image.

        status: 'exact' | 'derived' | 'unknown'
        """
        sha = sha256_bytes(png_bytes(img))
        for n, v in self.nodes.items():
            if v["manifest"]["content_sha256"] == sha:
                return {"status": "exact", "node": n, "distance": 0}
        near = self.nearest(img, 1)
        if near and near[0][0] <= MATCH_THRESHOLD:
            return {"status": "derived", "node": near[0][1], "distance": near[0][0]}
        return {"status": "unknown", "node": None,
                "distance": near[0][0] if near else None}
