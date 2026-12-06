"""Transformations that strip metadata / alter pixels (what a real upload does)."""
import io

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps


def jpeg(img, q=40):
    b = io.BytesIO()
    img.convert("RGB").save(b, "JPEG", quality=q)
    b.seek(0)
    return Image.open(b).convert("RGB")


def resize_half(img):
    w, h = img.size
    return img.resize((w // 2, h // 2), Image.BICUBIC)


def blur(img):
    return img.filter(ImageFilter.GaussianBlur(2))


def brightness(img):
    return ImageEnhance.Brightness(img).enhance(1.3)


def crop_center(img, frac=0.85):
    w, h = img.size
    dw, dh = int(w * (1 - frac) / 2), int(h * (1 - frac) / 2)
    return img.crop((dw, dh, w - dw, h - dh)).resize((w, h), Image.BICUBIC)


def screenshot(img):
    """Border + resize + low-quality JPEG, like a social-media screenshot."""
    w, h = img.size
    framed = ImageOps.expand(img, border=max(6, w // 40), fill=(245, 245, 245))
    return jpeg(framed.resize((int(w * 0.8), int(h * 0.8)), Image.BILINEAR), 55)


def noise(img, amp=12):
    a = np.asarray(img.convert("RGB"), dtype=np.int16)
    a = a + np.random.default_rng(0).integers(-amp, amp + 1, a.shape)
    return Image.fromarray(a.clip(0, 255).astype("uint8"))


ATTACKS = {
    "none": lambda i: i,
    "JPEG q40": jpeg,
    "resize 50%": resize_half,
    "blur": blur,
    "brightness +30%": brightness,
    "noise": noise,
    "crop 85%": crop_center,
    "screenshot": screenshot,
}
