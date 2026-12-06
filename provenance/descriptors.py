"""Learned copy-detection descriptor: SSCD (Pizzi et al., CVPR 2022, Meta AI).

A ResNet-50 trained with contrastive learning + entropy regularisation specifically
for image copy detection (DISC21). 512-d L2-normalised vector; compare with cosine
similarity. Much more robust than any global hash to crops, overlays and heavy
edits. Optional: needs torch + the TorchScript model
(`python scripts/download_models.py`). Without it, the system falls back to PDQ.
"""
import os
import threading
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
MODEL_URL = "https://dl.fbaipublicfiles.com/sscd-copy-detection/sscd_disc_mixup.torchscript.pt"
MODEL_PATH = Path(os.environ.get("SSCD_MODEL", ROOT / "external" / "models" / "sscd_disc_mixup.torchscript.pt"))
DIM = 512

_lock = threading.Lock()
_model = None
_failed = None


def available() -> bool:
    if os.environ.get("PROVENANCE_DISABLE_SSCD"):
        return False
    try:
        import torch  # noqa: F401
    except ImportError:
        return False
    return MODEL_PATH.exists()


def _load():
    global _model, _failed
    with _lock:
        if _model is None and _failed is None:
            try:
                import torch
                _model = torch.jit.load(str(MODEL_PATH), map_location="cpu").eval()
            except Exception as e:  # pragma: no cover
                _failed = e
    if _model is None:
        raise RuntimeError(f"SSCD model unavailable: {_failed}")
    return _model


_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _prep(img: Image.Image, size: int = 288) -> np.ndarray:
    """SSCD reference preprocessing: resize the short edge to 288, ImageNet norm."""
    img = img.convert("RGB")
    w, h = img.size
    s = size / min(w, h)
    img = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BILINEAR)
    a = (np.asarray(img, dtype=np.float32) / 255.0 - _MEAN) / _STD
    return a.transpose(2, 0, 1)


def embed(imgs) -> np.ndarray:
    """List of PIL images -> (N, 512) float32, L2-normalised."""
    import torch
    model = _load()
    out = []
    with torch.inference_mode():
        for im in imgs:  # images can have different aspect ratios -> one at a time
            x = torch.from_numpy(_prep(im))[None]
            out.append(model(x)[0].numpy())
    v = np.stack(out).astype(np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True).clip(1e-12)


def embed_one(img: Image.Image) -> np.ndarray:
    return embed([img])[0]
