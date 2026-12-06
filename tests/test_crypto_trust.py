import pytest

from provenance.crypto import Identity, IdentityError, canonical, key_filename, verify_signature
from provenance.trust import Authority, TrustError, TrustStore


@pytest.mark.parametrize("bad", ["../../escaped", "..\\x", "a/b", "", "x" * 65, "nul\x00", "a\nb"])
def test_identity_names_cannot_escape_key_dir(bad, tmp_path):
    with pytest.raises(IdentityError):
        Identity.create(bad, tmp_path / "keys", "pw")
    assert not any(p for p in tmp_path.rglob("*.key"))


def test_key_filename_has_no_path_characters():
    f = key_filename("Alice (artist)")
    assert "/" not in f and "\\" not in f and ".." not in f and f.endswith(".key")


def test_private_key_needs_passphrase(tmp_path):
    a = Identity.create("Alice", tmp_path, "correct horse")
    assert Identity.load("Alice", tmp_path, "correct horse").public_hex == a.public_hex
    with pytest.raises(IdentityError):
        Identity.load("Alice", tmp_path, "wrong")
    with pytest.raises(IdentityError):
        Identity.load("Alice", tmp_path, "")
    with pytest.raises(IdentityError):
        Identity.create("Bob", tmp_path, "")          # passphrase mandatory
    with pytest.raises(IdentityError):
        Identity.create("Alice", tmp_path, "x")       # no silent overwrite


def test_signatures():
    a = Identity.ephemeral("A")
    msg = canonical({"x": 1})
    sig = a.sign(msg)
    assert verify_signature(a.public_hex, msg, sig)
    assert not verify_signature(a.public_hex, canonical({"x": 2}), sig)
    assert not verify_signature(Identity.ephemeral("B").public_hex, msg, sig)
    assert not verify_signature("zz", msg, sig)


@pytest.fixture
def store(tmp_path):
    ca = Authority(Identity.ephemeral("CA"))
    return ca, TrustStore(tmp_path / "trust.json", ca.public_hex)


def test_enrolment_binds_name_to_key(store):
    ca, ts = store
    alice = Identity.ephemeral("Alice")
    ts.enroll(ca, "Alice", alice.public_hex)
    assert ts.validate("Alice", alice.public_hex, 2**40)[0]
    # impersonation: Mallory's key claiming to be Alice
    mallory = Identity.ephemeral("Mallory")
    ts.enroll(ca, "Mallory", mallory.public_hex)
    ok, why = ts.validate("Alice", mallory.public_hex, 2**40)
    assert not ok and "impersonation" in why
    # a fresh unenrolled key with the right name is not enough
    assert not ts.validate("Alice", Identity.ephemeral("Alice").public_hex, 2**40)[0]


def test_one_name_one_owner(store):
    ca, ts = store
    ts.enroll(ca, "Alice", Identity.ephemeral("Alice").public_hex)
    with pytest.raises(TrustError):
        ts.enroll(ca, "Alice", Identity.ephemeral("Alice").public_hex)


def test_only_the_pinned_authority_can_enrol(store):
    _, ts = store
    rogue = Authority(Identity.ephemeral("Rogue CA"))
    with pytest.raises(TrustError):
        ts.enroll(rogue, "Alice", Identity.ephemeral("Alice").public_hex)


def test_forged_certificate_rejected(store):
    ca, ts = store
    rogue = Authority(Identity.ephemeral("Rogue CA"))
    m = Identity.ephemeral("Mallory")
    ts.certs[m.key_id] = rogue.issue("Alice", m.public_hex)       # injected into the file
    ok, why = ts.validate("Alice", m.public_hex, 2**40)
    assert not ok and "trusted authority" in why


def test_revocation_applies_from_its_time(store):
    ca, ts = store
    a = Identity.ephemeral("Alice")
    ts.enroll(ca, "Alice", a.public_hex)
    nb = ts.certs[a.key_id]["body"]["not_before"]
    ts.revoke(ca, a.key_id, "key compromised", at=nb + 100)
    assert ts.validate("Alice", a.public_hex, nb + 50)[0]          # signed before revocation
    ok, why = ts.validate("Alice", a.public_hex, nb + 150)
    assert not ok and "revoked" in why
