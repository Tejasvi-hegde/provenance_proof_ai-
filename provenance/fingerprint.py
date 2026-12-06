"""Robust perceptual fingerprint (PDQ-style): 256-bit DCT hash.

Survives re-compression, resizing, mild blur/colour changes and screenshots,
i.e. the transformations that strip C2PA / EXIF metadata.
"""
import hashlib

import numpy as np
from PIL import Image

_N = 64   # working resolution
_K = 16   # low-frequency block kept -> 16*16 = 256 bits


def _dct_matrix(n: int) -> np.ndarray:
    k = np.arange(n)[:, None]
    i = np.arange(n)[None, :]
    m = np.cos(np.pi * (2 * i + 1) * k / (2 * n))
    m[0] *= 1 / np.sqrt(2)
    return m * np.sqrt(2 / n)


_D = _dct_matrix(_N)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def phash(img: Image.Image) -> str:
    """Return the 256-bit perceptual hash as a 64-char hex string."""
    g = img.convert("L").resize((_N, _N), Image.LANCZOS)
    x = np.asarray(g, dtype=np.float64)
    c = _D @ x @ _D.T
    block = c[:_K, :_K].flatten()
    bits = "".join("1" if b else "0" for b in block > np.median(block))
    return f"{int(bits, 2):064x}"


def hamming(a: str, b: str) -> int:
    return bin(int(a, 16) ^ int(b, 16)).count("1")
