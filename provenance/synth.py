"""Synthetic stand-ins for 'AI-generated' images and 'derivative' edits.

Lets the prototype run with no dataset or GPU. Real Stable Diffusion outputs
can be used instead via `seed_demo.py --images <folder>`.
"""
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

SIZE = 256


def _smooth_noise(rng, size):
    out = np.zeros((size, size, 3))
    for octave, amp in ((4, 1.0), (8, 0.6), (16, 0.35), (32, 0.2)):
        small = rng.random((octave, octave, 3))
        im = Image.fromarray((small * 255).astype("uint8")).resize(
            (size, size), Image.BICUBIC)
        out += amp * np.asarray(im, dtype=float)
    return (out / out.max() * 255).astype("uint8")


def base_image(seed: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    img = Image.fromarray(_smooth_noise(rng, SIZE))
    d = ImageDraw.Draw(img, "RGBA")
    for _ in range(int(rng.integers(5, 10))):
        x, y = rng.integers(0, SIZE - 60, 2)
        s = int(rng.integers(25, 90))
        col = tuple(int(c) for c in rng.integers(0, 255, 3)) + (200,)
        box = (int(x), int(y), int(x) + s, int(y) + s)
        if rng.random() < .5:
            d.ellipse(box, fill=col)
        else:
            d.rectangle(box, fill=col)
    return img


def derive(img: Image.Image, seed: int) -> Image.Image:
    """An 'AI edit': an inpainted object plus colour/contrast/smoothing change."""
    rng = np.random.default_rng(seed)
    out = img.copy().resize((SIZE, SIZE))
    d = ImageDraw.Draw(out, "RGBA")
    for _ in range(int(rng.integers(1, 3))):
        x, y = rng.integers(20, SIZE - 80, 2)
        s = int(rng.integers(30, 60))
        d.ellipse((int(x), int(y), int(x) + s, int(y) + s),
                  fill=tuple(int(c) for c in rng.integers(0, 255, 3)) + (230,))
    out = ImageEnhance.Color(out).enhance(float(rng.uniform(0.6, 1.5)))
    out = ImageEnhance.Contrast(out).enhance(float(rng.uniform(0.85, 1.2)))
    if rng.random() < .5:
        out = out.filter(ImageFilter.SMOOTH_MORE)
    return out
