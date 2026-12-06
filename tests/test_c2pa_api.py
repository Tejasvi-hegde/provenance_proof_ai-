import base64
import io

import pytest

from provenance import attacks

c2pa = pytest.importorskip("c2pa")


def test_c2pa_export_embeds_full_lineage(reg, lineage, tmp_path):
    from provenance.c2pa_export import export_c2pa, lineage_from_c2pa, read_c2pa
    data = export_c2pa(reg, lineage[2], tmp_path / "certs")
    store = read_c2pa(data)
    assert store is not None
    codes = [s.get("code") for s in store.get("validation_status", [])]
    # only complaint allowed: our test CA is not on the public C2PA trust list
    assert set(codes) <= {"signingCredential.untrusted"}, codes
    chain = lineage_from_c2pa(store)
    assert [x["node_id"] for x in chain] == list(lineage[::-1])
    assert chain[-1]["actions"] == ["c2pa.created"]
    assert chain[0]["actions"][0] == "c2pa.opened"


def test_c2pa_lost_after_screenshot_but_soft_binding_recovers(reg, lineage, tmp_path):
    from PIL import Image
    from provenance.c2pa_export import export_c2pa, read_c2pa
    data = export_c2pa(reg, lineage[2], tmp_path / "certs")
    shot = attacks.screenshot(Image.open(io.BytesIO(data)))
    buf = io.BytesIO()
    shot.save(buf, "JPEG")
    assert read_c2pa(buf.getvalue()) is None                    # metadata gone
    assert reg.identify(shot)["node"] == lineage[2]             # provenance recovered


def test_api_soft_binding_resolution(reg, lineage, tmp_path):
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    import api
    api._reg = reg
    api.DATA = tmp_path
    cl = TestClient(api.app)
    algs = cl.get("/services/supportedAlgorithms").json()
    assert any(a["alg"] == "org.provenance-proof.pdq.1" for a in algs["fingerprints"])
    # by binding
    h = reg._pdq_of(lineage[1])
    m = cl.get("/matches/byBinding", params={"alg": "org.provenance-proof.pdq.1",
                                            "value": base64.b64encode(bytes.fromhex(h)).decode()}).json()
    assert m["matches"][0]["manifestId"] == lineage[1]
    # by content (a stripped, recompressed copy)
    buf = io.BytesIO()
    attacks.jpeg(reg.image(lineage[2]), 40).save(buf, "JPEG")
    m = cl.post("/matches/byContent", content=buf.getvalue()).json()
    assert m["matches"][0]["manifestId"] == lineage[2]
    assert cl.post("/matches/byContent", content=b"not an image").status_code == 415
    # manifest + verification + log
    r = cl.get(f"/manifests/{lineage[2]}")
    assert r.status_code == 200 and r.headers["content-type"] == "application/c2pa"
    assert cl.get(f"/nodes/{lineage[2]}/verify").json()["verified"]
    sth = cl.get("/log/sth").json()
    assert sth["body"]["tree_size"] == 3
    assert len(cl.get(f"/log/proof/{lineage[0]}").json()["proof"]) == 2
    cons = cl.get("/log/consistency", params={"old": 1, "new": 3}).json()
    assert cons["proof"]
