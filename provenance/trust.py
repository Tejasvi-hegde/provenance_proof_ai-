"""Trust store: who is allowed to sign as whom.

Why it is needed: a signature only proves that *some* key signed a manifest.
Anyone could generate a key, write "creator": "Alice" and sign. So a registry authority (playing the role of a C2PA / X.509 certificate
authority) issues signed *certificates* binding an identity name to a public key.
Verifiers pin the authority's public key (the trust anchor) and accept a manifest
only if its key is certified for the claimed creator, and was not revoked, at the
time the transparency log recorded it.
"""
import json
import os
import time
from pathlib import Path

from .crypto import Identity, IdentityError, canonical, key_id, validate_name, verify_signature


def atomic_write(path: Path, text: str):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


class TrustError(Exception):
    pass


class Authority:
    """The registry's certificate authority (holds the CA signing key)."""

    def __init__(self, identity: Identity):
        self.identity = identity

    @property
    def public_hex(self):
        return self.identity.public_hex

    def issue(self, name: str, public_hex: str, role: str = "creator",
              not_before: int | None = None, serial: int = 0) -> dict:
        body = {"type": "identity-certificate", "subject": validate_name(name),
                "public_key": public_hex, "key_id": key_id(public_hex), "role": role,
                "not_before": int(time.time()) if not_before is None else int(not_before),
                "issuer": self.identity.name, "issuer_key": self.public_hex,
                "serial": serial}
        return {"body": body, "signature": self.identity.sign(canonical(body))}

    def revoke(self, kid: str, reason: str, at: int | None = None) -> dict:
        body = {"type": "revocation", "key_id": kid, "reason": reason,
                "revoked_at": int(time.time()) if at is None else int(at),
                "issuer_key": self.public_hex}
        return {"body": body, "signature": self.identity.sign(canonical(body))}


class TrustStore:
    """Certificates and revocations, persisted as JSON. Verification needs only the
    pinned anchor public key, not the authority's private key."""

    def __init__(self, path, anchor_hex: str):
        self.path = Path(path)
        self.anchor = anchor_hex
        self.certs: dict[str, dict] = {}        # key_id -> certificate
        self.revocations: dict[str, dict] = {}  # key_id -> revocation
        if self.path.exists():
            d = json.loads(self.path.read_text(encoding="utf-8"))
            self.certs, self.revocations = d["certs"], d["revocations"]

    def save(self):
        atomic_write(self.path, json.dumps(
            {"certs": self.certs, "revocations": self.revocations}, indent=1))

    # ------------------------------------------------------------- authority ops
    def enroll(self, authority: Authority, name: str, public_hex: str,
               role: str = "creator", allow_additional_key: bool = False) -> dict:
        """Certify name -> key. A name already bound to another active key is refused
        (one name, one owner) unless the operator explicitly allows key rotation."""
        if authority.public_hex != self.anchor:
            raise TrustError("this authority is not the pinned trust anchor")
        name = validate_name(name)
        kid = key_id(public_hex)
        if kid in self.certs:
            raise TrustError("this key is already enrolled")
        holders = [c for k, c in self.certs.items()
                   if c["body"]["subject"] == name and k not in self.revocations]
        if holders and not allow_additional_key:
            raise TrustError(f"the name {name!r} is already registered to another key")
        cert = authority.issue(name, public_hex, role, serial=len(self.certs) + 1)
        self.certs[kid] = cert
        self.save()
        return cert

    def revoke(self, authority: Authority, kid: str, reason: str, at: int | None = None):
        if authority.public_hex != self.anchor:
            raise TrustError("this authority is not the pinned trust anchor")
        if kid not in self.certs:
            raise TrustError("unknown key")
        self.revocations[kid] = authority.revoke(kid, reason, at)
        self.save()

    # --------------------------------------------------------------- verifier
    def names(self):
        return sorted({c["body"]["subject"] for k, c in self.certs.items()
                       if k not in self.revocations})

    def validate(self, name: str, public_hex: str, at_time: int) -> tuple[bool, str]:
        """Is `public_hex` certified for `name` at `at_time`? -> (ok, reason)."""
        try:
            kid = key_id(public_hex)
        except (ValueError, TypeError):
            return False, "malformed public key"
        cert = self.certs.get(kid)
        if cert is None:
            return False, "signing key is not certified by the registry authority"
        b = cert["body"]
        if b.get("issuer_key") != self.anchor or not verify_signature(
                self.anchor, canonical(b), cert["signature"]):
            return False, "certificate not signed by the trusted authority"
        if b["public_key"] != public_hex:
            return False, "certificate is for a different key"
        if b["subject"] != name:
            return False, f"key belongs to {b['subject']!r}, not {name!r} (impersonation)"
        if at_time < b["not_before"]:
            return False, "signed before the key was certified"
        rev = self.revocations.get(kid)
        if rev is not None:
            rb = rev["body"]
            if verify_signature(self.anchor, canonical(rb), rev["signature"]) \
                    and at_time >= rb["revoked_at"]:
                return False, f"key revoked ({rb['reason']})"
        return True, f"certified for {name!r}"


def load_or_create_authority(key_dir, passphrase: str, name="Registry Authority") -> Authority:
    try:
        return Authority(Identity.load(name, key_dir, passphrase))
    except IdentityError:
        return Authority(Identity.create(name, key_dir, passphrase))
