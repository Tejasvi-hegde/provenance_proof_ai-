"""Ed25519 creator keys and signing of manifests."""
import json
from pathlib import Path

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey, Ed25519PublicKey)


def canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()


class Identity:
    """A named creator (human or AI tool) with an Ed25519 key pair."""

    def __init__(self, name: str, key_dir: Path):
        self.name = name
        key_dir = Path(key_dir)
        key_dir.mkdir(parents=True, exist_ok=True)
        path = key_dir / f"{name}.key"
        if path.exists():
            self._sk = serialization.load_pem_private_key(path.read_bytes(), None)
        else:
            self._sk = Ed25519PrivateKey.generate()
            path.write_bytes(self._sk.private_bytes(
                serialization.Encoding.PEM,
                serialization.PrivateFormat.PKCS8,
                serialization.NoEncryption()))

    @property
    def public_hex(self) -> str:
        return self._sk.public_key().public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw).hex()

    def sign(self, payload: bytes) -> str:
        return self._sk.sign(payload).hex()


def verify_signature(public_hex: str, payload: bytes, sig_hex: str) -> bool:
    try:
        Ed25519PublicKey.from_public_bytes(bytes.fromhex(public_hex)).verify(
            bytes.fromhex(sig_hex), payload)
        return True
    except (InvalidSignature, ValueError):
        return False
