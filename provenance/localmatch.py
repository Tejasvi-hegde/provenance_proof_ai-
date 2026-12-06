"""Local-feature verification (ORB keypoints + RANSAC homography).

Global descriptors summarise the whole image, so a heavy crop changes them a lot.
Local keypoints survive cropping: if many keypoints of the query map onto a
registered image through a single geometric transform, the query is (part of) a
copy of it. Used as a second stage on the top-k candidates only (it is slower),
as the winners of the 2021 Image Similarity Challenge did.
"""
import numpy as np
from PIL import Image

MIN_INLIERS = 25


def _gray(img: Image.Image, max_side=640) -> np.ndarray:
    img = img.convert("L")
    if max(img.size) > max_side:
        img = img.copy()
        img.thumbnail((max_side, max_side), Image.BILINEAR)
    return np.asarray(img, dtype=np.uint8)


def features(img: Image.Image, n=1500):
    import cv2
    orb = cv2.ORB_create(nfeatures=n, scaleFactor=1.2, nlevels=8, fastThreshold=10)
    return orb.detectAndCompute(_gray(img), None)


def inliers(query: Image.Image, ref: Image.Image, q_feat=None, r_feat=None) -> int:
    """Number of RANSAC-consistent keypoint matches (0 if none)."""
    import cv2
    kq, dq = q_feat or features(query)
    kr, dr = r_feat or features(ref)
    if dq is None or dr is None or len(kq) < 8 or len(kr) < 8:
        return 0
    m = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(dq, dr, k=2)
    good = [a for pair in m if len(pair) == 2 for a, b in [pair] if a.distance < 0.8 * b.distance]
    if len(good) < 8:
        return 0
    src = np.float32([kq[g.queryIdx].pt for g in good])
    dst = np.float32([kr[g.trainIdx].pt for g in good])
    # similarity (rotation + scale + translation) is the right model for crops,
    # resizes and rotations, and more robust than a full homography
    _, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
                                          ransacReprojThreshold=6.0, maxIters=2000)
    return int(mask.sum()) if mask is not None else 0
