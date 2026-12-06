import numpy as np
import pytest

from provenance import attacks, descriptors, synth, watermark
from provenance.fingerprint import hamming, pdq, pdq_dihedral
from provenance.index import BinaryIndex, VectorIndex


def test_pdq_stable_under_mild_attacks():
    img = synth.base_image(3).resize((512, 512))
    h, q = pdq(img)
    assert len(h) == 64 and q > 0
    for fn in (lambda i: attacks.jpeg(i, 40), attacks.resize_half, attacks.blur):
        assert hamming(pdq(fn(img))[0], h) <= 40


def test_dihedral_catches_mirror_and_rotation():
    img = synth.base_image(4).resize((512, 512))
    h = pdq(img)[0]
    for fn in (attacks.hflip, attacks.rotate90):
        variants, _ = pdq_dihedral(fn(img))
        assert hamming(pdq(fn(img))[0], h) > 60          # plain hash fails
        assert min(hamming(v, h) for v in variants) <= 20  # dihedral recovers


def test_binary_index_matches_bruteforce():
    rng = np.random.default_rng(0)
    codes = rng.integers(0, 256, (500, 32), dtype=np.uint8)
    ix = BinaryIndex()
    ix.add_many([str(i) for i in range(500)], codes)
    q = codes[123].copy()
    q[0] ^= 0b111
    res = ix.search(q.tobytes().hex(), 3)
    assert res[0][1] == "123" and res[0][0] == 3


def test_vector_index():
    rng = np.random.default_rng(1)
    v = rng.standard_normal((100, 512)).astype(np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    ix = VectorIndex()
    ix.add_many([str(i) for i in range(100)], v)
    assert ix.search(v[42], 1)[0][1] == "42"


def test_identify_statuses(reg, lineage):
    g = lineage[2]
    assert reg.identify(reg.image(g))["status"] == "exact"
    r = reg.identify(attacks.jpeg(reg.image(g), 40))
    assert r["status"] == "derived" and r["node"] == g
    assert reg.identify(attacks.gamma(synth.base_image(99999).rotate(30), 0.5))["status"] in ("unknown", "related")


def test_attack_suite_runs():
    img = synth.base_image(5)
    for label, (_, fn) in attacks.SUITE_FLAT.items():
        assert fn(img, 1).mode == "RGB", label


@pytest.mark.skipif(not descriptors.available(), reason="SSCD model not installed")
def test_sscd_survives_heavy_crop():
    from pathlib import Path
    from PIL import Image
    p = sorted(Path("external/diffusiondb/part1").glob("*.png"))
    if len(p) < 2:
        pytest.skip("no real images")
    a, b = Image.open(p[0]).convert("RGB"), Image.open(p[1]).convert("RGB")
    va, vb, vc = descriptors.embed([a, b, attacks.crop_random(a, 0.6, 1)])
    assert va @ vc > 0.5 > va @ vb


@pytest.mark.slow
@pytest.mark.skipif(not watermark.available(), reason="trustmark not installed")
def test_watermark_roundtrip_and_jpeg():
    img = synth.base_image(6).resize((512, 512))
    w = watermark.embed(img, 123456789)
    assert watermark.detect(attacks.jpeg(w, 50)) == 123456789
    assert watermark.detect(img) is None
