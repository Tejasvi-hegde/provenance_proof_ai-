"""Provenance registry: signed manifests + trust store + transparency log + soft bindings.

Every asset is a node. node_id = SHA-256(canonical manifest). A manifest lists its
parents' node ids (several are allowed: composites, style references), so changing
any ancestor changes every descendant's id (Merkle DAG).

A lineage verifies only if, for every node up to the roots:
  1. the manifest hashes to its node id,
  2. the Ed25519 signature is valid,
  3. the signing key is CERTIFIED for the claimed creator by the pinned registry
     authority, and was not revoked, at the trusted log time        (trust.py)
  4. the node is in the append-only transparency log under a validly signed tree
     head, and every parent was logged before its child             (tlog.py)
  5. the stored pixels still match the hard binding (SHA-256).

At registration the registry enforces a policy:
  - the creator must be enrolled and hold the key (passphrase),
  - "laundering" is refused: an image that matches an existing asset must declare
    it (or one of its descendants) as a parent, it cannot become a new root,
  - each declared parent must plausibly be the source of the new image,
  - exact duplicates are refused.
"""
import io
import json
import secrets
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from . import config, descriptors, localmatch, watermark
from .crypto import Identity, canonical, verify_signature
from .fingerprint import PDQ_ALG, hamming, pdq, pdq_dihedral, sha256_bytes
from .index import BinaryIndex, VectorIndex
from .tlog import TransparencyLog
from .trust import Authority, TrustStore, atomic_write

SCHEMA = "provenance-proof/1"

# C2PA digitalSourceType vocabulary (IPTC)
SRC_AI = "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia"
SRC_AI_COMPOSITE = "http://cv.iptc.org/newscodes/digitalsourcetype/compositeWithTrainedAlgorithmicMedia"
SRC_DIGITAL = "http://cv.iptc.org/newscodes/digitalsourcetype/digitalCreation"


class PolicyError(Exception):
    """Registration refused by registry policy."""


class LaunderingError(PolicyError):
    def __init__(self, msg, nodes):
        super().__init__(msg)
        self.nodes = nodes


class ParentMismatchError(PolicyError):
    pass


class DuplicateError(PolicyError):
    def __init__(self, msg, node):
        super().__init__(msg)
        self.node = node


def png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "PNG")
    return buf.getvalue()


@dataclass
class Features:
    sha256: str
    pdq: str
    pdq_variants: list
    quality: int
    sscd: np.ndarray | None = None
    image: Image.Image | None = field(default=None, repr=False)
    _orb: object = field(default=None, repr=False)

    def orb(self):
        if self._orb is None and self.image is not None:
            self._orb = localmatch.features(self.image)
        return self._orb


def make_action(tool: str, parents: list, model: str = "", model_hash: str = "",
                prompt: str = "", seed=None, strength=None, extra: dict | None = None) -> dict:
    """A C2PA-style action record describing how the asset was made."""
    params = {k: v for k, v in {"model": model, "model_hash": model_hash, "prompt": prompt,
                                "seed": seed, "strength": strength}.items()
              if v not in ("", None)}
    params.update(extra or {})
    return {"action": "c2pa.edited" if parents else "c2pa.created",
            "softwareAgent": tool,
            "digitalSourceType": (SRC_AI_COMPOSITE if len(parents) > 1 else SRC_AI),
            "parameters": params}


class Registry:
    def __init__(self, root, use_sscd: bool | None = None, use_watermark: bool | None = None,
                 use_faiss: bool = False):
        self.root = Path(root)
        self.assets = self.root / "assets"
        self.db_path = self.root / "registry.json"
        anchors_path = self.root / "anchors.json"
        if not anchors_path.exists():
            raise FileNotFoundError(
                f"{anchors_path} missing: create the registry with Registry.create() "
                "(or run `python seed_demo.py`)")
        self.anchors = json.loads(anchors_path.read_text(encoding="utf-8"))
        self.trust = TrustStore(self.root / "trust.json", self.anchors["authority"])
        self.log = TransparencyLog(self.root / "log.json", self.anchors["log"])
        self.nodes: dict[str, dict] = {}
        if self.db_path.exists():
            d = json.loads(self.db_path.read_text(encoding="utf-8"))
            if d.get("schema") != SCHEMA:
                raise ValueError("old registry format: run `python seed_demo.py` to rebuild")
            self.nodes = d["nodes"]
        self.use_sscd = descriptors.available() if use_sscd is None else use_sscd
        self.use_watermark = watermark.available() if use_watermark is None else use_watermark
        self._lock = threading.RLock()
        self._authority: Authority | None = None
        self._log_operator: Identity | None = None
        self._children: dict[str, list] = {}
        self._wm: dict[int, str] = {}
        self.pdq_index = BinaryIndex(use_faiss=use_faiss)
        self.sscd_index = VectorIndex(use_faiss=use_faiss)
        self._rebuild_indexes()

    # ------------------------------------------------------------ setup
    @classmethod
    def create(cls, root, authority: Identity, log_operator: Identity, **kw) -> "Registry":
        root = Path(root)
        (root / "assets").mkdir(parents=True, exist_ok=True)
        atomic_write(root / "anchors.json", json.dumps({
            "authority": authority.public_hex, "authority_name": authority.name,
            "log": log_operator.public_hex, "log_name": log_operator.name}, indent=1))
        reg = cls(root, **kw)
        reg.attach_operators(authority, log_operator)
        reg.save()
        return reg

    def attach_operators(self, authority: Identity, log_operator: Identity):
        """Give this process the registry's private operator keys (server side).
        Verification never needs them; registration and enrolment do."""
        if authority.public_hex != self.anchors["authority"] or \
                log_operator.public_hex != self.anchors["log"]:
            raise PermissionError("operator keys do not match the pinned anchors")
        self._authority = Authority(authority)
        self._log_operator = log_operator

    @property
    def can_write(self) -> bool:
        return self._authority is not None and self._log_operator is not None

    def save(self):
        atomic_write(self.db_path, json.dumps({"schema": SCHEMA, "nodes": self.nodes}, indent=1))

    def _sscd_cache_path(self):
        return self.root / "sscd_cache.npz"

    def _rebuild_indexes(self):
        self._children = {n: [] for n in self.nodes}
        self._wm = {}
        ids = list(self.nodes)
        for n in ids:
            m = self.nodes[n]["manifest"]
            for p in m["parents"]:
                self._children.setdefault(p, []).append(n)
            for sb in m.get("soft_bindings", []):
                if sb["alg"] == watermark.ALG:
                    self._wm[int(sb["value"])] = n
        self.pdq_index = BinaryIndex(use_faiss=self.pdq_index.use_faiss)
        if ids:
            self.pdq_index.add_many(ids, np.stack([
                np.frombuffer(bytes.fromhex(self._pdq_of(n)), np.uint8) for n in ids]))
        self.sscd_index = VectorIndex(use_faiss=self.sscd_index.use_faiss)
        if self.use_sscd and ids:
            cache = {}
            if self._sscd_cache_path().exists():
                z = np.load(self._sscd_cache_path())
                cache = dict(zip(z["ids"].tolist(), z["vecs"]))
            missing = [n for n in ids if n not in cache]
            if missing:
                for n, v in zip(missing, descriptors.embed([self.image(n) for n in missing])):
                    cache[n] = v
                self._save_sscd_cache(cache)
            self.sscd_index.add_many(ids, np.stack([cache[n] for n in ids]))

    def _save_sscd_cache(self, cache: dict):
        ids = list(cache)
        np.savez(self._sscd_cache_path(), ids=np.array(ids),
                 vecs=np.stack([cache[i] for i in ids]).astype(np.float32))

    def _pdq_of(self, node_id: str) -> str:
        for sb in self.nodes[node_id]["manifest"]["soft_bindings"]:
            if sb["alg"] == PDQ_ALG:
                return sb["value"]
        raise KeyError("node has no PDQ soft binding")

    # ---------------------------------------------------------- features
    def features(self, img: Image.Image, need_sscd: bool = True) -> Features:
        img = img.convert("RGB")
        variants, q = pdq_dihedral(img)
        f = Features(sha256=sha256_bytes(png_bytes(img)), pdq=variants[0],
                     pdq_variants=variants, quality=q, image=img)
        if need_sscd and self.use_sscd:
            f.sscd = descriptors.embed_one(img)
        return f

    # ------------------------------------------------------------- enrol
    def enroll(self, name: str, public_hex: str, **kw):
        if not self.can_write:
            raise PermissionError("registry is read-only (no operator keys)")
        with self._lock:
            return self.trust.enroll(self._authority, name, public_hex, **kw)

    # ---------------------------------------------------------- register
    def register(self, img: Image.Image, creator: Identity, tool: str = "",
                 parents: list | str | None = None, note: str = "", *,
                 action: dict | None = None, add_watermark: bool = False,
                 enforce_policy: bool = True) -> str:
        """Sign, check policy, log and store a new asset. Returns its node id.
        If add_watermark, the stored (and returned via .image()) asset carries an
        invisible TrustMark watermark: publish THAT version."""
        if not self.can_write:
            raise PermissionError("registry is read-only (no operator keys)")
        parents = [parents] if isinstance(parents, str) else list(parents or [])
        if len(set(parents)) != len(parents):
            raise ValueError("duplicate parent")
        with self._lock:
            for p in parents:
                if p not in self.nodes:
                    raise KeyError(f"unknown parent {p[:12]}")
            ok, why = self.trust.validate(creator.name, creator.public_hex, int(time.time()))
            if not ok:
                raise PolicyError(f"creator not authorised: {why}")

            img = img.convert("RGB")
            feats = self.features(img)
            attestation = {"policy": "1"}
            if enforce_policy:
                attestation.update(self._check_policy(feats, parents))

            wm_id = None
            if add_watermark:
                if not self.use_watermark:
                    raise RuntimeError("watermarking unavailable (pip install trustmark)")
                wm_id = self._new_wm_id()
                img = watermark.embed(img, wm_id)
                feats = self.features(img)

            data = png_bytes(img)
            bindings = [{"alg": PDQ_ALG, "value": feats.pdq, "quality": feats.quality}]
            if wm_id is not None:
                bindings.append({"alg": watermark.ALG, "value": str(wm_id)})
            manifest = {
                "schema": SCHEMA,
                "content_sha256": sha256_bytes(data),
                "soft_bindings": bindings,
                "parents": parents,
                "creator": creator.name,
                "public_key": creator.public_hex,
                "actions": [action or make_action(tool, parents)],
                "note": note,
                "claimed_time": int(time.time()),
            }
            payload = canonical(manifest)
            node_id = sha256_bytes(payload)
            if node_id in self.nodes:
                raise DuplicateError("identical manifest already registered", node_id)
            self.assets.mkdir(parents=True, exist_ok=True)
            (self.assets / f"{node_id}.png").write_bytes(data)
            self.nodes[node_id] = {"manifest": manifest, "signature": creator.sign(payload)}
            self.log.append(self._log_operator, node_id, attestation)
            self.save()
            # indexes
            self._children[node_id] = []
            for p in parents:
                self._children.setdefault(p, []).append(node_id)
            if wm_id is not None:
                self._wm[wm_id] = node_id
            self.pdq_index.add(node_id, feats.pdq)
            if self.use_sscd and feats.sscd is not None:
                self.sscd_index.add(node_id, feats.sscd)
                cache = {}
                if self._sscd_cache_path().exists():
                    z = np.load(self._sscd_cache_path())
                    cache = dict(zip(z["ids"].tolist(), z["vecs"]))
                cache[node_id] = feats.sscd
                self._save_sscd_cache(cache)
            return node_id

    def _new_wm_id(self) -> int:
        while True:
            w = secrets.randbits(watermark.BITS)
            if w and w not in self._wm:
                return w

    def _check_policy(self, f: Features, parents: list) -> dict:
        # Matches inside the declared parents' lineage family (ancestors, siblings,
        # cousins) are expected for a new edit; matches anywhere else are laundering.
        allowed = set()
        for p in parents:
            allowed |= self.family(p)

        def dup(node, msg):
            if node in allowed:
                raise DuplicateError(msg + " (nothing was changed)", node)
            raise LaunderingError(msg + f", owned by {self.creator(node)}: it cannot be "
                                  "registered as new work", [node])
        # 1. exact / near-exact duplicate of anything already registered
        for n, v in self.nodes.items():
            if v["manifest"]["content_sha256"] == f.sha256:
                dup(n, "this exact image is already registered")
        near = self.pdq_index.search(f.pdq_variants, 1)
        if near and near[0][0] <= config.DUPLICATE_PDQ:
            dup(near[0][1], f"near-identical to a registered asset (PDQ distance {near[0][0]})")
        # 2. laundering: it matches registered content outside its declared lineage
        matched = [c for c in self.candidates(f) if c["match"]]
        conflicts = [c for c in matched if c["node"] not in allowed]
        if conflicts:
            who = ", ".join(f"{self.nodes[c['node']]['manifest']['creator']} "
                            f"({c['node'][:10]}, via {'/'.join(c['via'])})" for c in conflicts[:3])
            raise LaunderingError(
                "image matches registered content not declared as a parent: " + who +
                ". Declare it as a parent (derivative) instead of registering it as "
                "original work.", [c["node"] for c in conflicts])
        # 3. each declared parent must plausibly be a source of this image
        sims = {}
        for p in parents:
            s = self.similarity(f, p)
            ok = (s["pdq"] <= config.PARENT_PDQ
                  or (s["sscd"] is not None and s["sscd"] >= config.PARENT_SSCD))
            if not ok:
                s["inliers"] = localmatch.inliers(f.image, self.image(p), q_feat=f.orb())
                ok = s["inliers"] >= config.PARENT_INLIERS
            if not ok:
                raise ParentMismatchError(
                    f"declared parent {p[:10]} does not resemble this image "
                    f"(PDQ {s['pdq']}, SSCD {s['sscd']}): parent claims are checked")
            sims[p] = s
        return {"parent_similarity": sims}

    # ------------------------------------------------------------- graph
    def parents(self, node_id: str) -> list:
        return list(self.nodes[node_id]["manifest"]["parents"]) if node_id in self.nodes else []

    def children(self, node_id: str) -> list:
        return list(self._children.get(node_id, []))

    def roots(self) -> list:
        return [n for n, v in self.nodes.items() if not v["manifest"]["parents"]]

    def leaves(self) -> list:
        return [n for n in self.nodes if not self._children.get(n)]

    def ancestors(self, node_id: str) -> set:
        out, stack = set(), list(self.parents(node_id))
        while stack:
            p = stack.pop()
            if p not in out:
                out.add(p)
                stack.extend(self.parents(p))
        return out

    def descendants(self, node_id: str) -> set:
        out, stack = set(), list(self.children(node_id))
        while stack:
            c = stack.pop()
            if c not in out:
                out.add(c)
                stack.extend(self.children(c))
        return out

    def lineage_roots(self, node_id: str) -> set:
        anc = self.ancestors(node_id) | {node_id}
        return {n for n in anc if not self.parents(n)}

    def family(self, node_id: str) -> set:
        """Every node in the same lineage tree(s) as node_id."""
        out = set()
        for r in self.lineage_roots(node_id):
            out |= {r} | self.descendants(r)
        return out

    def chain(self, node_id: str) -> list:
        """node -> first parent -> ... -> root (the primary line, for display)."""
        out, cur, seen = [], node_id, set()
        while cur is not None and cur not in seen:
            seen.add(cur)
            out.append(cur)
            ps = self.parents(cur)
            cur = ps[0] if ps else None
        return out

    def image(self, node_id: str) -> Image.Image:
        return Image.open(self.assets / f"{node_id}.png").convert("RGB")

    def creator(self, node_id: str) -> str:
        return self.nodes[node_id]["manifest"]["creator"]

    def tool(self, node_id: str) -> str:
        a = self.nodes[node_id]["manifest"].get("actions") or [{}]
        return a[0].get("softwareAgent", "")

    # ------------------------------------------------------------ verify
    def verify_node(self, node_id: str) -> dict:
        rec = self.nodes.get(node_id)
        if rec is None:
            return {"node": node_id, "ok": False, "checks": {}, "why": "missing node"}
        m = rec["manifest"]
        payload = canonical(m)
        checks = {}
        checks["manifest hash"] = (sha256_bytes(payload) == node_id,
                                   "matches node id" if sha256_bytes(payload) == node_id
                                   else "manifest altered (hash mismatch)")
        sig_ok = verify_signature(m.get("public_key", ""), payload, rec.get("signature", ""))
        checks["signature"] = (sig_ok, "valid Ed25519 signature" if sig_ok else "bad signature")
        in_log, log_why, entry = self.log.check(node_id)
        checks["transparency log"] = (in_log, log_why)
        at = entry["log_time"] if entry else int(time.time())
        checks["identity"] = self.trust.validate(m.get("creator", ""), m.get("public_key", ""), at)
        f = self.assets / f"{node_id}.png"
        px_ok = f.exists() and sha256_bytes(f.read_bytes()) == m.get("content_sha256")
        checks["pixels"] = (px_ok, "stored image matches its SHA-256" if px_ok
                            else "stored image does not match its hash")
        order_ok, order_why = True, "parents logged before child"
        for p in m.get("parents", []):
            pe = self.log.entry(p)
            if entry is None or pe is None or pe["index"] >= entry["index"]:
                order_ok, order_why = False, f"parent {p[:10]} not logged before child"
        checks["ordering"] = (order_ok, order_why)
        bad = [f"{k}: {why}" for k, (ok, why) in checks.items() if not ok]
        return {"node": node_id, "ok": not bad, "checks": checks,
                "creator": m.get("creator"), "tool": (m.get("actions") or [{}])[0].get("softwareAgent"),
                "log_time": entry["log_time"] if entry else None,
                "why": "; ".join(bad) or "valid"}

    def verify_chain(self, node_id: str):
        """Verify a node and ALL its ancestors (every parent of a multi-parent node).
        Returns (ok, [report]) in breadth-first order, child first; each report has
        a 'depth' (0 = queried node, 1 = parent, ...)."""
        report, ok, seen = [], True, set()
        frontier = [(node_id, 0)]
        while frontier:
            nxt = []
            for n, d in frontier:
                if n in seen:
                    continue
                seen.add(n)
                r = self.verify_node(n)
                r["depth"] = d
                report.append(r)
                ok &= r["ok"]
                if n in self.nodes:
                    nxt += [(p, d + 1) for p in self.nodes[n]["manifest"]["parents"]]
            frontier = nxt
        return ok, report

    def audit(self):
        return self.log.audit()

    # ---------------------------------------------------------- retrieval
    def similarity(self, f: Features, node_id: str) -> dict:
        d = min(hamming(v, self._pdq_of(node_id)) for v in f.pdq_variants)
        s = None
        if f.sscd is not None:
            v = self.sscd_index.get(node_id)
            if v is not None:
                s = float(v @ f.sscd)
        return {"pdq": d, "sscd": s}

    @staticmethod
    def score(pdq_d: int, sscd: float | None) -> float:
        """Single ranking score in [0, 1]. The learned descriptor (when present) is
        better at telling generations apart; PDQ breaks ties for near-exact copies."""
        s_pdq = max(0.0, 1.0 - pdq_d / 128.0)
        return s_pdq if sscd is None else 0.75 * sscd + 0.25 * s_pdq

    def candidates(self, f: Features, k: int | None = None, rerank: bool = True) -> list:
        """Top-k registered assets for a query, with all evidence.
        Stage 1: PDQ (dihedral) + SSCD nearest neighbours. Stage 2 (rerank): ORB
        keypoint verification for candidates the global descriptors are unsure of."""
        k = k or config.TOPK
        pool = {n for _, n, _ in self.pdq_index.search(f.pdq_variants, k)}
        if f.sscd is not None and len(self.sscd_index):
            pool |= {n for _, n in self.sscd_index.search(f.sscd, k)}
        out = []
        for n in pool:
            s = self.similarity(f, n)
            via = []
            if s["pdq"] <= config.PDQ_MATCH:
                via.append("PDQ")
            if s["sscd"] is not None and s["sscd"] >= config.SSCD_MATCH:
                via.append("SSCD")
            out.append({"node": n, "pdq": s["pdq"], "sscd": s["sscd"], "inliers": None,
                        "score": self.score(s["pdq"], s["sscd"]), "via": via})
        out.sort(key=lambda c: -c["score"])
        # Keypoints are a FALLBACK: only consulted when no global descriptor matched
        # (heavy crops, collages). A collage that contains half of an image would
        # otherwise out-rank the image itself.
        if rerank and f.image is not None and not any(c["via"] for c in out):
            for c in out[:k]:
                c["inliers"] = localmatch.inliers(f.image, self.image(c["node"]), q_feat=f.orb())
                if c["inliers"] >= config.MIN_INLIERS:
                    c["via"].append("keypoints")
            out.sort(key=lambda c: (-bool(c["via"]), -(c["inliers"] or 0), -c["score"]))
        else:
            out.sort(key=lambda c: (-bool(c["via"]), -c["score"]))
        for c in out:
            c["match"] = bool(c["via"])
        return out[:k]

    def identify(self, img: Image.Image, use_watermark: bool | None = None) -> dict:
        """Find where an arbitrary (possibly stripped / modified) image came from.

        status: 'exact'     byte-identical to a registered asset
                'watermark' decoded watermark id, confirmed by a fingerprint
                'derived'   confident fingerprint / descriptor / keypoint match
                'related'   only meets the looser parent-claim thresholds (weak)
                'unknown'   nothing matches
        Also returns the ranked candidates and whether the generation is ambiguous
        (e.g. the query sits between a parent and its child)."""
        f = self.features(img)
        for n, v in self.nodes.items():
            if v["manifest"]["content_sha256"] == f.sha256:
                return {"status": "exact", "node": n, "distance": 0, "candidates": [],
                        "ambiguous": False, "watermark": None, "quality": f.quality}
        cands = self.candidates(f)
        wm = None
        use_wm = self.use_watermark if use_watermark is None else use_watermark
        if use_wm and self._wm:
            wid = watermark.detect(f.image)
            if wid is not None:
                n = self._wm.get(wid)
                wm = {"id": wid, "node": n, "confirmed": False}
                if n is not None:
                    s = self.similarity(f, n)
                    conf = s["pdq"] <= config.WM_CONFIRM_PDQ or (
                        s["sscd"] is not None and s["sscd"] >= config.WM_CONFIRM_SSCD)
                    wm["confirmed"] = conf
                    wm.update(s)
                    # an edit of a watermarked asset can still carry its ancestor's
                    # watermark: prefer a better-matching registered descendant
                    best = cands[0] if cands else None
                    if conf and best and best["match"] and best["node"] in self.descendants(n) \
                            and best["score"] > self.score(s["pdq"], s["sscd"]):
                        wm["note"] = "watermark inherited from an ancestor"
                        conf = False
                    if conf:
                        return {"status": "watermark", "node": n, "distance": s["pdq"],
                                "candidates": cands, "ambiguous": False, "watermark": wm,
                                "quality": f.quality}
        best = cands[0] if cands else None
        if best and best["match"]:
            amb = len(cands) > 1 and cands[1]["match"] and \
                best["score"] - cands[1]["score"] < config.AMBIGUITY_MARGIN
            return {"status": "derived", "node": best["node"], "distance": best["pdq"],
                    "candidates": cands, "ambiguous": bool(amb), "watermark": wm,
                    "quality": f.quality}
        if best and (best["pdq"] <= config.PARENT_PDQ or (
                best["sscd"] is not None and best["sscd"] >= config.PARENT_SSCD)):
            # not a confident match, but similar enough to be a heavy edit of it
            return {"status": "related", "node": best["node"], "distance": best["pdq"],
                    "candidates": cands, "ambiguous": False, "watermark": wm,
                    "quality": f.quality}
        return {"status": "unknown", "node": None,
                "distance": best["pdq"] if best else None, "candidates": cands,
                "ambiguous": False, "watermark": wm, "quality": f.quality}
