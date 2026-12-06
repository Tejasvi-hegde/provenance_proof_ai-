"""HTTP lookup service, following the C2PA Soft Binding Resolution API (C2PA 2.x).

    uvicorn api:app --port 8000        # docs at http://localhost:8000/docs

C2PA-shaped endpoints (paths, parameters and response shapes as in the spec):
  GET  /services/supportedAlgorithms
  GET  /matches/byBinding?alg=...&value=<base64>&maxResults=10
  POST /matches/byContent?maxResults=10        (body: the image bytes)
  GET  /manifests/{manifestId}                 (application/c2pa)
Project-specific endpoints:
  GET  /nodes/{node_id}/verify                 full lineage verification report
  GET  /log/sth                                latest signed tree head
  GET  /log/proof/{node_id}                    inclusion proof
  GET  /log/consistency?old=..&new=..          consistency proof between two heads
The service is read-only: it needs only the public trust anchors, not any private key.
"""
import base64
import io
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import Response
from PIL import Image, UnidentifiedImageError

from provenance import watermark
from provenance.fingerprint import PDQ_ALG
from provenance.registry import Registry

ROOT = Path(__file__).parent
DATA = ROOT / "data"
SSCD_ALG = "org.provenance-proof.sscd.1"
MAX_UPLOAD = 25 * 1024 * 1024

app = FastAPI(title="Provenance Proof - Soft Binding Resolution API", version="1.0")
_reg: Registry | None = None


def reg() -> Registry:
    global _reg
    if _reg is None:
        _reg = Registry(DATA)
    return _reg


def _pct(c: dict) -> int:
    return int(round(100 * max(0.0, min(1.0, c["score"]))))


@app.get("/services/supportedAlgorithms")
def supported():
    wms = [{"alg": watermark.ALG}] if reg().use_watermark else []
    fps = [{"alg": PDQ_ALG}] + ([{"alg": SSCD_ALG}] if reg().use_sscd else [])
    return {"watermarks": wms, "fingerprints": fps}


@app.get("/matches/byBinding")
def by_binding(alg: str, value: str, maxResults: int = Query(10, ge=1, le=100)):
    r = reg()
    try:
        raw = base64.b64decode(value, validate=True)
    except ValueError:
        raise HTTPException(400, "value must be base64")
    if alg == PDQ_ALG:
        if len(raw) != 32:
            raise HTTPException(400, "PDQ value must be 32 bytes")
        hits = r.pdq_index.search(raw.hex(), maxResults)
        return {"matches": [{"manifestId": n, "similarityScore": max(0, round(100 * (1 - d / 128)))}
                            for d, n, _ in hits]}
    if alg == watermark.ALG:
        wid = int.from_bytes(raw, "big")
        n = r._wm.get(wid)
        return {"matches": [{"manifestId": n, "similarityScore": 100}] if n else []}
    raise HTTPException(400, f"unsupported alg {alg!r}")


@app.post("/matches/byContent")
async def by_content(request: Request, maxResults: int = Query(10, ge=1, le=100)):
    body = await request.body()
    if len(body) > MAX_UPLOAD:
        raise HTTPException(413, "image too large")
    try:
        img = Image.open(io.BytesIO(body))
        img.load()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(415, "not a supported image")
    res = reg().identify(img)
    matches = []
    if res["status"] in ("exact", "watermark"):
        matches.append({"manifestId": res["node"], "similarityScore": 100})
    for c in res["candidates"]:
        if c["match"] and c["node"] not in {m["manifestId"] for m in matches}:
            matches.append({"manifestId": c["node"], "similarityScore": _pct(c)})
    return {"matches": matches[:maxResults]}


@app.get("/manifests/{manifestId}")
def manifest(manifestId: str):
    r = reg()
    if manifestId not in r.nodes:
        raise HTTPException(404, "unknown manifest")
    from provenance.c2pa_export import manifest_store_bytes
    data = manifest_store_bytes(r, manifestId, DATA / "certs")
    return Response(content=data, media_type="application/c2pa")


@app.get("/nodes/{node_id}/verify")
def verify(node_id: str):
    r = reg()
    if node_id not in r.nodes:
        raise HTTPException(404, "unknown node")
    ok, rep = r.verify_chain(node_id)
    return {"verified": ok, "report": [
        {**{k: v for k, v in x.items() if k != "checks"},
         "checks": {k: {"ok": a, "detail": b} for k, (a, b) in x["checks"].items()}} for x in rep]}


@app.get("/log/sth")
def sth():
    h = reg().log.head()
    if not h:
        raise HTTPException(404, "empty log")
    return h


@app.get("/log/proof/{node_id}")
def proof(node_id: str):
    r = reg()
    if r.log.entry(node_id) is None:
        raise HTTPException(404, "not logged")
    return r.log.prove(node_id)


@app.get("/log/consistency")
def consistency(old: int, new: int):
    r = reg()
    try:
        p = r.log.tree.consistency_proof(old, new)
    except IndexError:
        raise HTTPException(400, "bad sizes")
    return {"old": old, "new": new, "old_root": r.log.tree.root(old).hex(),
            "new_root": r.log.tree.root(new).hex(), "proof": [x.hex() for x in p]}
