import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from provenance import config, synth  # noqa: E402
from provenance.crypto import Identity  # noqa: E402
from provenance.registry import Registry  # noqa: E402


@pytest.fixture
def ops():
    return Identity.ephemeral("Registry Authority"), Identity.ephemeral("Transparency Log")


@pytest.fixture
def reg(tmp_path, ops, monkeypatch):
    """Fresh registry with PDQ only (fast, no model downloads) and fixed thresholds."""
    for k, v in {"PDQ_MATCH": 70, "PARENT_PDQ": 105, "DUPLICATE_PDQ": 8,
                 "MIN_INLIERS": 25, "PARENT_INLIERS": 25}.items():
        monkeypatch.setattr(config, k, v)
    return Registry.create(tmp_path / "reg", *ops, use_sscd=False, use_watermark=False)


@pytest.fixture
def people(reg):
    alice, bob, mallory = (Identity.ephemeral(n) for n in ("Alice", "Bob", "Mallory"))
    for p in (alice, bob, mallory):
        reg.enroll(p.name, p.public_hex)
    return alice, bob, mallory


@pytest.fixture
def lineage(reg, people):
    """root (Alice) -> child (Alice) -> grand (Bob)."""
    alice, bob, _ = people
    img = synth.base_image(1)
    r = reg.register(img, alice, "t2i")
    c_img = synth.derive(img, 2)
    c = reg.register(c_img, alice, "edit", r)
    g = reg.register(synth.derive(c_img, 3), bob, "remix", c)
    return r, c, g
