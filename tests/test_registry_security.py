"""Every attack from the security review, plus the policy checks."""
import shutil

import pytest

from provenance import attacks, synth
from provenance.crypto import Identity, canonical
from provenance.fingerprint import sha256_bytes
from provenance.registry import (DuplicateError, LaunderingError, ParentMismatchError, PolicyError,
                                 Registry)


def test_honest_lineage_verifies(reg, lineage):
    r, c, g = lineage
    ok, rep = reg.verify_chain(g)
    assert ok, rep
    assert [x["depth"] for x in rep] == [0, 1, 2]
    assert all(all(v[0] for v in x["checks"].values()) for x in rep)
    assert reg.audit()[0]


def test_registry_reloads_and_still_verifies(reg, lineage):
    reg2 = Registry(reg.root, use_sscd=False, use_watermark=False)
    assert reg2.verify_chain(lineage[2])[0]
    assert not reg2.can_write                     # no operator keys -> read-only
    with pytest.raises(PermissionError):
        reg2.register(synth.base_image(5), Identity.ephemeral("x"), "t")


def test_attack1_resign_with_own_key_claiming_someone_else(reg, people, lineage):
    """A valid signature by an uncertified key must not verify."""
    _, _, mallory = people
    r = lineage[0]
    m = dict(reg.nodes[r]["manifest"])
    m["public_key"] = mallory.public_hex          # still says creator = Alice
    payload = canonical(m)
    nid = sha256_bytes(payload)
    shutil.copy(reg.assets / f"{r}.png", reg.assets / f"{nid}.png")
    reg.nodes[nid] = {"manifest": m, "signature": mallory.sign(payload)}
    rep = reg.verify_node(nid)
    assert not rep["ok"]
    assert not rep["checks"]["identity"][0] and "impersonation" in rep["checks"]["identity"][1]
    assert not rep["checks"]["transparency log"][0]


def test_attack1b_fresh_key_with_victims_name(reg, lineage):
    impostor = Identity.ephemeral("Alice")
    with pytest.raises(PolicyError, match="not certified"):
        reg.register(synth.base_image(42), impostor, "t2i")


def test_attack2_launder_copy_as_new_root(reg, people, lineage):
    _, _, mallory = people
    stolen = attacks.jpeg(attacks.resize(reg.image(lineage[2]), 0.6), 50)
    with pytest.raises(LaunderingError) as e:
        reg.register(stolen, mallory, "text-to-image")
    assert lineage[2] in e.value.nodes


def test_attack2b_launder_mirrored_copy(reg, people, lineage):
    _, _, mallory = people
    with pytest.raises(LaunderingError):
        reg.register(attacks.hflip(reg.image(lineage[1])), mallory, "text-to-image")


def test_new_original_work_is_accepted(reg, people, lineage):
    _, _, mallory = people
    n = reg.register(synth.base_image(9_000), mallory, "text-to-image")
    assert reg.verify_chain(n)[0]


def test_derivative_declaring_its_parent_is_accepted(reg, people, lineage):
    _, _, mallory = people
    n = reg.register(synth.derive(reg.image(lineage[2]), 77), mallory, "edit", lineage[2])
    assert reg.verify_chain(n)[0]
    assert reg.ancestors(n) == set(lineage)


def test_fake_parent_claim_refused(reg, people, lineage):
    _, _, mallory = people
    unrelated = attacks.gamma(synth.base_image(31337).rotate(45), 0.4)
    with pytest.raises(ParentMismatchError):
        reg.register(unrelated, mallory, "edit", lineage[2])


def test_duplicate_refused(reg, people, lineage):
    alice = people[0]
    with pytest.raises(DuplicateError):
        reg.register(reg.image(lineage[2]), alice, "again", lineage[2])


def test_tamper_creator_detected_for_node_and_descendants(reg, lineage):
    r, c, g = lineage
    reg.nodes[c]["manifest"]["creator"] = "Mallory"
    ok, rep = reg.verify_chain(g)
    assert not ok
    bad = {x["node"] for x in rep if not x["ok"]}
    assert c in bad and g not in bad              # g itself fine, but its chain is broken
    assert "manifest hash" in reg.verify_node(c)["why"]


def test_tamper_pixels_detected(reg, lineage):
    synth.base_image(777).save(reg.assets / f"{lineage[1]}.png")
    rep = reg.verify_node(lineage[1])
    assert not rep["ok"] and not rep["checks"]["pixels"][0]


def test_reattach_to_other_parent_detected(reg, people, lineage):
    other = reg.register(synth.base_image(4242), people[1], "t2i")
    g = lineage[2]
    reg.nodes[g]["manifest"]["parents"] = [other]
    assert not reg.verify_node(g)["ok"]


def test_backdated_parent_link_detected(reg, people, lineage):
    """A child cannot point at a parent that was logged after it."""
    alice = people[0]
    late = reg.register(synth.base_image(5555), alice, "t2i")      # logged last
    r = lineage[0]
    m = dict(reg.nodes[r]["manifest"])
    m["parents"] = [late]
    payload = canonical(m)
    nid = sha256_bytes(payload)
    shutil.copy(reg.assets / f"{r}.png", reg.assets / f"{nid}.png")
    reg.nodes[nid] = {"manifest": m, "signature": alice.sign(payload)}
    reg.log.entries.insert(0, {"index": 0, "node_id": nid, "log_time": 0, "attestation": {}})
    rep = reg.verify_node(nid)
    assert not rep["ok"]


def test_multi_parent_dag(reg, people, lineage):
    bob = people[1]
    other_root = reg.register(synth.base_image(808), bob, "t2i")
    a, b = reg.image(lineage[2]), reg.image(other_root)
    w, h = a.size
    collage = a.copy()
    collage.paste(b.crop((w // 2, 0, w, h)), (w // 2, 0))
    from provenance import config
    config.PARENT_PDQ = 128                        # PDQ-only fixture: halves differ a lot
    n = reg.register(collage, bob, "collage", [lineage[2], other_root])
    ok, rep = reg.verify_chain(n)
    assert ok
    assert {x["node"] for x in rep} == {n, other_root, *lineage}
    assert reg.nodes[n]["manifest"]["actions"][0]["digitalSourceType"].endswith(
        "compositeWithTrainedAlgorithmicMedia")


def test_unknown_parent_and_duplicate_parent_rejected(reg, people):
    with pytest.raises(KeyError):
        reg.register(synth.base_image(1), people[0], "x", "f" * 64)
    with pytest.raises(ValueError):
        reg.register(synth.base_image(1), people[0], "x", ["a", "a"])
