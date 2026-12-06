"""Invisible watermark soft binding: Adobe TrustMark (C2PA alg "com.adobe.trustmark.Q").

The registry assigns each asset a unique 40-bit watermark id and embeds it in the
pixels (PSNR ~43 dB, invisible). Even if every fingerprint fails (heavy crop,
adversarial perturbation of the hash), a decoded watermark id points straight at
the manifest. As in Adobe's "Durable Content Credentials", a watermark hit is only
accepted when a fingerprint check also agrees, so a watermark copied onto an
unrelated image (spoofing) is rejected.

Optional: needs `pip install trustmark` (and torch). The model downloads on first use.
"""
import os
import threading

from PIL import Image

ALG = "com.adobe.trustmark.Q"
BITS = 40              # BCH_SUPER: strongest error correction, 40-bit payload

_lock = threading.Lock()
_tm = None


def available() -> bool:
    if os.environ.get("PROVENANCE_DISABLE_WATERMARK"):
        return False
    try:
        import trustmark  # noqa: F401
        return True
    except ImportError:
        return False


def _model():
    global _tm
    with _lock:
        if _tm is None:
            from trustmark import TrustMark
            _tm = TrustMark(verbose=False, model_type="Q",
                            encoding_type=TrustMark.Encoding.BCH_SUPER, loadRemover=False)
    return _tm


def to_bits(wm_id: int) -> str:
    return format(wm_id, f"0{BITS}b")


def embed(img: Image.Image, wm_id: int, strength: float = 1.0) -> Image.Image:
    return _model().encode(img.convert("RGB"), to_bits(wm_id), MODE="binary",
                           WM_STRENGTH=strength).convert("RGB")


def detect(img: Image.Image) -> int | None:
    """Decoded watermark id, or None if no valid (error-corrected) watermark."""
    try:
        bits, ok, _ = _model().decode(img.convert("RGB"), MODE="binary")
    except Exception:
        return None
    if not ok or not bits or len(bits) < BITS:
        return None
    return int(bits[:BITS], 2)
