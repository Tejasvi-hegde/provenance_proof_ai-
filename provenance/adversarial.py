"""Adversarial evasion attack on the PDQ fingerprint (in the spirit of Jain et al.,
USENIX Security 2022, white-box DCT attack).

PDQ thresholds 256 low-frequency DCT coefficients of a 64x64 luminance image at
their median. An attacker who knows this can push the coefficients closest to the
median across it by adding a smooth, low-amplitude pattern built from the same DCT
basis functions. Few pixels change much, so the image looks the same (PSNR > 30 dB)
but its hash moves past the match threshold.

Used by the benchmark to measure (a) how easily the hash alone is evaded and
(b) whether the learned descriptor and the watermark still catch the image.
"""
import numpy as np
from PIL import Image

from .fingerprint import hamming, pdq


def _dct_rows(n=64, k=16, skip_dc=True):
    i = np.arange(n)[None, :]
    u = np.arange(1, k + 1)[:, None] if skip_dc else np.arange(k)[:, None]
    m = np.cos(np.pi * (2 * i + 1) * u / (2 * n)) * np.sqrt(2 / n)
    return m  # (k, n), orthonormal rows


_D = _dct_rows()


def _luma(a):
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


def psnr(a: Image.Image, b: Image.Image) -> float:
    x = np.asarray(a.convert("RGB"), np.float64)
    y = np.asarray(b.convert("RGB").resize(a.size), np.float64)
    mse = ((x - y) ** 2).mean()
    return float("inf") if mse == 0 else 10 * np.log10(255 ** 2 / mse)


def _coeffs(arr):
    y = _luma(arr)
    small = np.asarray(Image.fromarray(y.astype(np.float32), mode="F").resize((64, 64), Image.BOX))
    C = (_D @ small @ _D.T).ravel()
    return C, np.median(C)


def _perturb(arr, orig_side, n_flip, margin):
    """One attack step: take the n_flip coefficients that are still on their
    ORIGINAL side of the median and closest to it, and push them across."""
    H, W = arr.shape[:2]
    C, med = _coeffs(arr)
    gap = C - med
    still = np.sign(gap) == orig_side
    cand = np.where(still)[0]
    order = cand[np.argsort(np.abs(gap[cand]))[:n_flip]]
    dC = np.zeros(256)
    g = gap[order]
    dC[order] = -g - np.sign(g) * margin
    d64 = _D.T @ dC.reshape(16, 16) @ _D            # back to 64x64 pixel space
    dfull = np.asarray(Image.fromarray(d64.astype(np.float32), mode="F").resize((W, H), Image.BICUBIC))
    return np.clip(arr + dfull[..., None], 0, 255)


def evade_pdq(img: Image.Image, target_distance: int, min_psnr: float = 30.0,
              max_iter: int = 40) -> dict:
    """Search for the smallest perturbation that moves the PDQ hash at least
    `target_distance` bits away while keeping PSNR >= min_psnr."""
    img = img.convert("RGB")
    h0, _ = pdq(img)
    base = np.asarray(img, np.float64)
    C0, med0 = _coeffs(base)
    orig_side = np.sign(C0 - med0)
    best = {"success": False, "image": img, "distance": 0, "psnr": float("inf")}
    arr = base.copy()
    for it in range(max_iter):
        arr = _perturb(arr, orig_side, n_flip=12, margin=1.5)
        adv = Image.fromarray(arr.round().astype(np.uint8))
        d = hamming(pdq(adv)[0], h0)
        p = psnr(img, adv)
        if p < min_psnr:
            break
        best = {"success": d >= target_distance, "image": adv, "distance": d, "psnr": p,
                "iterations": it + 1}
        if d >= target_distance:
            break
    return best
