"""Export / import real C2PA Content Credentials (via the official c2pa-python SDK).

Export: the asset is written as a JPEG/PNG carrying a signed C2PA manifest with
  - c2pa.actions.v2     how it was made (created / edited, tool, model, prompt...)
  - c2pa.soft-binding   our PDQ fingerprint (+ TrustMark watermark id): the
                        bindings a C2PA validator uses to find the manifest again
                        after metadata is stripped (C2PA "durable credentials")
  - ingredients         every parent, relationship "parentOf", each carrying its
                        OWN signed C2PA manifest, so the whole lineage nests in the file
  - org.provenance-proof.registration
                        node id, creator, creator's Ed25519 signature, transparency
                        log entry + inclusion proof (verifiable with this project)
The C2PA claim is signed by the registry with an X.509 certificate chain generated
here (a test CA, not on the public C2PA trust list, so validators report the
signer as untrusted while the signature and bindings validate).

Import: read_c2pa() returns the manifest store and validation state of any image
with Content Credentials (e.g. from Adobe Firefly, OpenAI, Google, Leica cameras).
"""
import datetime as dt
import io
import json
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

from .fingerprint import PDQ_ALG
from . import watermark

CLAIM_GENERATOR = {"name": "provenance-proof", "version": "1.0"}


# ------------------------------------------------------------------ certificates
def make_cert_chain(out_dir, org="Provenance Proof Registry (test)") -> tuple[bytes, bytes]:
    """Create (once) a test root CA + signing certificate. Returns (chain_pem, key_pem).
    ES256 (P-256) is used because it is the most widely supported C2PA algorithm."""
    out_dir = Path(out_dir)
    chain_p, key_p = out_dir / "c2pa_chain.pem", out_dir / "c2pa_signer.key"
    if chain_p.exists() and key_p.exists():
        return chain_p.read_bytes(), key_p.read_bytes()
    out_dir.mkdir(parents=True, exist_ok=True)
    now = dt.datetime.now(dt.timezone.utc)
    ca_key = ec.generate_private_key(ec.SECP256R1())
    ca_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, f"{org} Root CA"),
                         x509.NameAttribute(NameOID.ORGANIZATION_NAME, org)])
    ca = (x509.CertificateBuilder().subject_name(ca_name).issuer_name(ca_name)
          .public_key(ca_key.public_key()).serial_number(x509.random_serial_number())
          .not_valid_before(now - dt.timedelta(days=1)).not_valid_after(now + dt.timedelta(days=3650))
          .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
          .add_extension(x509.KeyUsage(digital_signature=False, content_commitment=False,
                                       key_encipherment=False, data_encipherment=False,
                                       key_agreement=False, key_cert_sign=True, crl_sign=True,
                                       encipher_only=False, decipher_only=False), critical=True)
          .add_extension(x509.SubjectKeyIdentifier.from_public_key(ca_key.public_key()), critical=False)
          .sign(ca_key, hashes.SHA256()))
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, f"{org} Signer"),
                      x509.NameAttribute(NameOID.ORGANIZATION_NAME, org)])
    leaf = (x509.CertificateBuilder().subject_name(name).issuer_name(ca_name)
            .public_key(key.public_key()).serial_number(x509.random_serial_number())
            .not_valid_before(now - dt.timedelta(days=1)).not_valid_after(now + dt.timedelta(days=730))
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
            .add_extension(x509.KeyUsage(digital_signature=True, content_commitment=False,
                                         key_encipherment=False, data_encipherment=False,
                                         key_agreement=False, key_cert_sign=False, crl_sign=False,
                                         encipher_only=False, decipher_only=False), critical=True)
            .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.EMAIL_PROTECTION]), critical=False)
            .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()), critical=False)
            .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False)
            .sign(ca_key, hashes.SHA256()))
    chain = leaf.public_bytes(serialization.Encoding.PEM) + ca.public_bytes(serialization.Encoding.PEM)
    key_pem = key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                serialization.NoEncryption())
    chain_p.write_bytes(chain)
    key_p.write_bytes(key_pem)
    return chain, key_pem


def _signer(cert_dir):
    import c2pa
    chain, key = make_cert_chain(cert_dir)
    return c2pa.Signer.from_info(c2pa.C2paSignerInfo(c2pa.C2paSigningAlg.ES256, chain, key, None))


# ------------------------------------------------------------------ manifest
def manifest_definition(reg, node_id: str) -> dict:
    rec = reg.nodes[node_id]
    m = rec["manifest"]
    actions = []
    for a in m.get("actions", []):
        act = {"action": a.get("action", "c2pa.edited"),
               "softwareAgent": {"name": a.get("softwareAgent") or "unknown"},
               "digitalSourceType": a.get("digitalSourceType")}
        if a.get("parameters"):
            act["parameters"] = {"description": json.dumps(a["parameters"], ensure_ascii=False)[:1000]}
        actions.append({k: v for k, v in act.items() if v})
    if m["parents"]:
        # C2PA: the first action of a derivative must be c2pa.opened, pointing at
        # the parent ingredient(s); the edit follows
        actions.insert(0, {"action": "c2pa.opened", "parameters": {
            "ingredientIds": [f"parent_{i}" for i in range(len(m["parents"]))]}})
    bindings = []
    for sb in m.get("soft_bindings", []):
        bindings.append({"alg": sb["alg"], "value": sb["value"]})
    proof = reg.log.prove(node_id) if reg.log.entry(node_id) else None
    assertions = [
        {"label": "c2pa.actions.v2", "data": {"actions": actions}},
        {"label": "org.provenance-proof.registration", "data": {
            "node_id": node_id, "manifest": m, "creator_signature": rec["signature"],
            "trust_anchor": reg.anchors["authority"], "log_key": reg.anchors["log"],
            "log": proof}},
    ]
    if bindings:
        assertions.append({"label": "org.provenance-proof.soft-bindings", "data": {"bindings": bindings}})
    return {"claim_generator_info": [CLAIM_GENERATOR],
            "title": f"{m['creator']} - {node_id[:12]}",
            "format": "image/jpeg",
            "assertions": assertions}


def export_c2pa(reg, node_id: str, cert_dir, fmt: str = "image/jpeg", _cache=None) -> bytes:
    """Signed image bytes with the node's full lineage embedded as C2PA ingredients."""
    import c2pa
    cache = {} if _cache is None else _cache
    if node_id in cache:
        return cache[node_id]
    definition = manifest_definition(reg, node_id)
    definition["format"] = fmt
    builder = c2pa.Builder(definition)
    for i, p in enumerate(reg.parents(node_id)):
        pbytes = export_c2pa(reg, p, cert_dir, fmt, cache)
        builder.add_ingredient({"title": f"parent {p[:12]}", "relationship": "parentOf",
                                "label": f"parent_{i}"}, fmt, io.BytesIO(pbytes))
    src = io.BytesIO()
    reg.image(node_id).save(src, "JPEG" if fmt == "image/jpeg" else "PNG", quality=95)
    src.seek(0)
    dst = io.BytesIO()
    manifest_bytes = builder.sign(_signer(cert_dir), fmt, src, dst)
    cache[node_id] = dst.getvalue()
    cache[("manifest", node_id)] = manifest_bytes
    return cache[node_id]


def manifest_store_bytes(reg, node_id: str, cert_dir) -> bytes:
    """The raw signed C2PA manifest store (media type application/c2pa)."""
    cache = {}
    export_c2pa(reg, node_id, cert_dir, _cache=cache)
    return cache[("manifest", node_id)]


# ------------------------------------------------------------------ import
def read_c2pa(data: bytes, fmt: str = "image/jpeg") -> dict | None:
    """Manifest store of an image with Content Credentials, or None if it has none."""
    import c2pa
    try:
        r = c2pa.Reader(fmt, io.BytesIO(data))
    except Exception:
        return None
    try:
        store = json.loads(r.json())
        try:
            store["_validation_state"] = r.get_validation_state()
        except Exception:
            pass
        return store
    finally:
        try:
            r.close()
        except Exception:
            pass


def lineage_from_c2pa(store: dict) -> list[dict]:
    """Walk active manifest -> parentOf ingredients -> ... ; returns a list of
    {title, creator, node_id, actions} from the asset back to its roots."""
    manifests = store.get("manifests", {})
    out, cur, seen = [], store.get("active_manifest"), set()
    while cur and cur in manifests and cur not in seen:
        seen.add(cur)
        man = manifests[cur]
        reg = next((a["data"] for a in man.get("assertions", [])
                    if a.get("label") == "org.provenance-proof.registration"), {})
        acts = next((a["data"].get("actions", []) for a in man.get("assertions", [])
                     if a.get("label", "").startswith("c2pa.actions")), [])
        out.append({"title": man.get("title"), "node_id": reg.get("node_id"),
                    "creator": (reg.get("manifest") or {}).get("creator"),
                    "actions": [a.get("action") for a in acts],
                    "signer": (man.get("signature_info") or {}).get("issuer")})
        nxt = [i.get("active_manifest") for i in man.get("ingredients", [])
               if i.get("relationship") == "parentOf" and i.get("active_manifest")]
        cur = nxt[0] if nxt else None
    return out
