"""Perceptual fingerprints (soft bindings) + baselines.

Main fingerprint: Meta's PDQ (reference implementation via the `pdqhash` package):
256 bits, plus a quality score, plus the 8 dihedral variants (rotations / flips)
so a rotated or mirrored copy still matches.

Baselines for the benchmark: a 256-bit DCT hash (`dct256`) and the classic
64-bit aHash / dHash / pHash.
"""
import hashlib

import numpy as np
from PIL import Image

PDQ_ALG = "org.provenance-proof.pdq.1"   # our namespaced soft-binding alg id (see docs)

_POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ------------------------------------------------------------------ bit helpers
def bits_to_hex(bits) -> str:
    bits = np.asarray(bits, dtype=np.uint8).ravel()
    return np.packbits(bits).tobytes().hex()


def hex_to_bytes(h: str) -> np.ndarray:
    return np.frombuffer(bytes.fromhex(h), dtype=np.uint8)


def hamming(a: str, b: str) -> int:
    return int(_POP[np.bitwise_xor(hex_to_bytes(a), hex_to_bytes(b))].sum())


def hamming_many(q: np.ndarray, db: np.ndarray) -> np.ndarray:
    """q: (B,) uint8 packed hash, db: (N, B) -> (N,) distances. Vectorised."""
    return _POP[np.bitwise_xor(db, q[None, :])].sum(axis=1, dtype=np.int32)


def _rgb(img: Image.Image) -> np.ndarray:
    img = img.convert("RGB")
    # PDQ downsamples internally; very large inputs are pre-shrunk for speed
    if max(img.size) > 1024:
        img = img.copy()
        img.thumbnail((1024, 1024), Image.BILINEAR)
    return np.ascontiguousarray(np.asarray(img, dtype=np.uint8))


# --------------------------------------------------------------------- PDQ
def pdq(img: Image.Image) -> tuple[str, int]:
    """(256-bit hash as 64 hex chars, quality 0-100). Quality < ~50 means the
    image is too flat for the hash to be reliable."""
    import pdqhash
    bits, quality = pdqhash.compute(_rgb(img))
    return bits_to_hex(bits), int(quality)


def pdq_dihedral(img: Image.Image) -> tuple[list[str], int]:
    """The 8 hashes of the image under rotations by 90 degrees and mirroring.
    Register the original hash; query with all 8 and take the minimum distance."""
    import pdqhash
    hashes, quality = pdqhash.compute_dihedral(_rgb(img))
    return [bits_to_hex(h) for h in hashes], int(quality)


# ---------------------------------------------------------------- baselines
_N, _K = 64, 16


def _dct_matrix(n: int) -> np.ndarray:
    k = np.arange(n)[:, None]
    i = np.arange(n)[None, :]
    m = np.cos(np.pi * (2 * i + 1) * k / (2 * n))
    m[0] *= 1 / np.sqrt(2)
    return m * np.sqrt(2 / n)


_D64 = _dct_matrix(64)
_D32 = _dct_matrix(32)


def dct256(img: Image.Image) -> str:
    """256-bit DCT hash: low 16x16 DCT block thresholded at its median (baseline)."""
    g = np.asarray(img.convert("L").resize((_N, _N), Image.LANCZOS), dtype=np.float64)
    c = _D64 @ g @ _D64.T
    block = c[:_K, :_K].flatten()
    return bits_to_hex(block > np.median(block))


def ahash(img: Image.Image) -> str:
    g = np.asarray(img.convert("L").resize((8, 8), Image.LANCZOS), dtype=np.float64)
    return bits_to_hex(g > g.mean())


def dhash(img: Image.Image) -> str:
    g = np.asarray(img.convert("L").resize((9, 8), Image.LANCZOS), dtype=np.float64)
    return bits_to_hex(g[:, 1:] > g[:, :-1])


def phash64(img: Image.Image) -> str:
    """Classic 64-bit pHash (as in the `imagehash` library)."""
    g = np.asarray(img.convert("L").resize((32, 32), Image.LANCZOS), dtype=np.float64)
    c = (_D32 @ g @ _D32.T)[:8, :8]
    return bits_to_hex(c > np.median(c))


BASELINE_HASHES = {"aHash-64": ahash, "dHash-64": dhash, "pHash-64": phash64,
                   "DCT-256": dct256, "PDQ": lambda im: pdq(im)[0]}
