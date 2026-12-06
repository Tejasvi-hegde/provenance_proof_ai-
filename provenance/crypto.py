"""Ed25519 creator keys, signing and verification.

Security notes
- Key files are named by a hash of the identity name, never by the raw name, so a
  name such as "../../x" cannot write outside the key directory.
- Private keys are stored as passphrase-encrypted PKCS#8 PEM. Loading an identity
  requires the passphrase (so typing someone's name in the UI is not enough to sign
  as them).
- A key on its own proves nothing about WHO signed. The binding name -> key is made
  by the registry's trust store (see trust.py), the role X.509 certificates play in C2PA.
"""
import hashlib
import json
import re
from pathlib import Path

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey, Ed25519PublicKey)

MAX_NAME_LEN = 64
_NAME_OK = re.compile(r"^[\w .,()'@+-]+$", re.UNICODE)


class IdentityError(Exception):
    pass


def canonical(obj) -> bytes:
    """Deterministic JSON encoding used for everything that is hashed or signed."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode("utf-8")


def validate_name(name: str) -> str:
    name = (name or "").strip()
    if not name or len(name) > MAX_NAME_LEN or not _NAME_OK.match(name) or ".." in name:
        raise IdentityError(
            f"invalid identity name {name!r}: 1-{MAX_NAME_LEN} letters, digits, "
            "spaces and . , ( ) ' @ + - _ only")
    return name


def key_filename(name: str) -> str:
    """File name for a key: slug + hash of the exact name (no path characters)."""
    name = validate_name(name)
    slug = re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")[:24] or "id"
    return f"{slug}-{hashlib.sha256(name.encode()).hexdigest()[:12]}.key"


def public_hex_of(sk: Ed25519PrivateKey) -> str:
    return sk.public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw).hex()


def key_id(public_hex: str) -> str:
    """Short, stable identifier of a public key (like an X.509 key identifier)."""
    return hashlib.sha256(bytes.fromhex(public_hex)).hexdigest()[:16]


class Identity:
    """A named creator (human, organisation or AI service) holding an Ed25519 key."""

    def __init__(self, name: str, sk: Ed25519PrivateKey):
        self.name = validate_name(name)
        self._sk = sk

    # -------------------------------------------------------------- key files
    @classmethod
    def create(cls, name: str, key_dir, passphrase: str, overwrite=False) -> "Identity":
        if not passphrase:
            raise IdentityError("a passphrase is required to protect the private key")
        path = Path(key_dir) / key_filename(name)
        if path.exists() and not overwrite:
            raise IdentityError(f"an identity named {name!r} already exists")
        path.parent.mkdir(parents=True, exist_ok=True)
        sk = Ed25519PrivateKey.generate()
        path.write_bytes(sk.private_bytes(
            serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
            serialization.BestAvailableEncryption(passphrase.encode())))
        return cls(name, sk)

    @classmethod
    def load(cls, name: str, key_dir, passphrase: str) -> "Identity":
        path = Path(key_dir) / key_filename(name)
        if not path.exists():
            raise IdentityError(f"no key found for {name!r}")
        try:
            sk = serialization.load_pem_private_key(
                path.read_bytes(), (passphrase or "").encode() or None)
        except (ValueError, TypeError) as e:
            raise IdentityError("wrong passphrase") from e
        return cls(name, sk)

    @classmethod
    def ephemeral(cls, name: str) -> "Identity":
        """In-memory identity (tests, benchmarks, attacker simulations)."""
        return cls(name, Ed25519PrivateKey.generate())

    # ------------------------------------------------------------------ use
    @property
    def public_hex(self) -> str:
        return public_hex_of(self._sk)

    @property
    def key_id(self) -> str:
        return key_id(self.public_hex)

    def sign(self, payload: bytes) -> str:
        return self._sk.sign(payload).hex()


def verify_signature(public_hex: str, payload: bytes, sig_hex: str) -> bool:
    try:
        Ed25519PublicKey.from_public_bytes(bytes.fromhex(public_hex)).verify(
            bytes.fromhex(sig_hex), payload)
        return True
    except (InvalidSignature, ValueError, TypeError):
        return False
