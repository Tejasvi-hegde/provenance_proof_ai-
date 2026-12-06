"""Decision thresholds.

These are CALIBRATED, not guessed: `python evaluate.py` picks them on the
validation split (target false-match rate 0.1 %) and writes
results/calibration.json, which overrides the defaults below at import time.
PDQ_MATCH and SSCD_MATCH below come from a full run on 100 real lineages
(validation split, pair-level false-match rate 1e-5). The remaining values are
conservative defaults until calibration.json is produced.
"""
import json
from pathlib import Path

# --- "is this image a copy of a registered asset?" (identification + laundering check)
PDQ_MATCH = 61          # max Hamming distance of 256
SSCD_MATCH = 0.695      # min cosine similarity
MIN_INLIERS = 25        # min RANSAC keypoint inliers (2nd stage, top-k only)

# --- "is the claimed parent plausibly the source of this derivative?" (looser:
# a heavy AI edit changes much more than a re-upload does)
PARENT_PDQ = 110
PARENT_SSCD = 0.30
PARENT_INLIERS = 15

# --- watermark hits must be confirmed by a (very loose) fingerprint agreement
WM_CONFIRM_PDQ = 115
WM_CONFIRM_SSCD = 0.20

# --- exact duplicates (re-registering the same picture) are refused
DUPLICATE_PDQ = 8

# --- ranking
TOPK = 5
AMBIGUITY_MARGIN = 0.03   # top-2 scores closer than this -> generation is ambiguous

_cal = Path(__file__).resolve().parent.parent / "results" / "calibration.json"
if _cal.exists():
    try:
        for _k, _v in json.loads(_cal.read_text(encoding="utf-8")).get("thresholds", {}).items():
            if _k.isupper() and _k in globals():
                globals()[_k] = type(globals()[_k])(_v)
    except (ValueError, OSError):
        pass
