"""Image transformations: what happens to an image between creation and a viewer.

Each attack is a function img -> img. `SUITE` lists every attack family at several
strengths (mild -> severe) for the benchmark; `ATTACKS` is the short list the
demo UI shows. Random attacks take a seed so results are reproducible.
"""
import io

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageOps


def _rgb(img):
    return img.convert("RGB")


# ---------------------------------------------------------------- compression
def jpeg(img, q=40):
    b = io.BytesIO()
    _rgb(img).save(b, "JPEG", quality=int(q))
    b.seek(0)
    return Image.open(b).convert("RGB")


def webp(img, q=50):
    b = io.BytesIO()
    _rgb(img).save(b, "WEBP", quality=int(q))
    b.seek(0)
    return Image.open(b).convert("RGB")


# -------------------------------------------------------------------- geometry
def resize(img, f=0.5):
    w, h = img.size
    return img.resize((max(8, int(w * f)), max(8, int(h * f))), Image.BICUBIC)


def resize_half(img):
    return resize(img, 0.5)


def crop_center(img, frac=0.85, rescale=True):
    w, h = img.size
    dw, dh = int(w * (1 - frac) / 2), int(h * (1 - frac) / 2)
    out = img.crop((dw, dh, w - dw, h - dh))
    return out.resize((w, h), Image.BICUBIC) if rescale else out


def crop_random(img, frac=0.7, seed=0):
    """Keep `frac` of width and height at a random position (no rescale)."""
    rng = np.random.default_rng(seed)
    w, h = img.size
    cw, ch = int(w * frac), int(h * frac)
    x, y = int(rng.integers(0, w - cw + 1)), int(rng.integers(0, h - ch + 1))
    return img.crop((x, y, x + cw, y + ch))


def rotate(img, deg=10):
    return _rgb(img).rotate(deg, resample=Image.BICUBIC, expand=False, fillcolor=(0, 0, 0))


def rotate90(img):
    return img.transpose(Image.Transpose.ROTATE_90)


def hflip(img):
    return ImageOps.mirror(img)


def stretch(img, fx=1.4):
    w, h = img.size
    return img.resize((int(w * fx), h), Image.BICUBIC)


def pad(img, frac=0.2, color=(255, 255, 255)):
    w, h = img.size
    return ImageOps.expand(_rgb(img), border=(int(w * frac), int(h * frac)), fill=color)


# ---------------------------------------------------------------- photometric
def blur(img, r=2):
    return img.filter(ImageFilter.GaussianBlur(r))


def brightness(img, f=1.3):
    return ImageEnhance.Brightness(img).enhance(f)


def contrast(img, f=1.5):
    return ImageEnhance.Contrast(img).enhance(f)


def saturation(img, f=0.0):
    return ImageEnhance.Color(img).enhance(f)


def gamma(img, g=1.8):
    a = np.asarray(_rgb(img), dtype=np.float32) / 255
    return Image.fromarray((np.power(a, g) * 255).clip(0, 255).astype("uint8"))


def instagram_filter(img):
    """Warm vintage filter: tint + contrast + vignette."""
    a = np.asarray(_rgb(img), dtype=np.float32)
    a = a * np.array([1.08, 1.0, 0.85]) + np.array([12, 4, -8])
    h, w = a.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)
    a *= (1 - 0.35 * np.clip(r - 0.4, 0, 1))[..., None]
    return contrast(Image.fromarray(a.clip(0, 255).astype("uint8")), 1.15)


def noise(img, amp=12, seed=0):
    a = np.asarray(_rgb(img), dtype=np.int16)
    a = a + np.random.default_rng(seed).integers(-amp, amp + 1, a.shape)
    return Image.fromarray(a.clip(0, 255).astype("uint8"))


def sharpen(img):
    return img.filter(ImageFilter.UnsharpMask(radius=2, percent=150))


# -------------------------------------------------------------------- overlays
def _font(size):
    for name in ("arial.ttf", "DejaVuSans-Bold.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def text_overlay(img, text="@user  #ai  #art", frac=0.1, seed=0):
    out = _rgb(img).copy()
    w, h = out.size
    d = ImageDraw.Draw(out)
    rng = np.random.default_rng(seed)
    f = _font(max(10, int(h * frac)))
    x, y = int(rng.integers(0, max(1, w // 3))), int(rng.integers(0, max(1, h - int(h * frac) - 5)))
    d.text((x, y), text, font=f, fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
    return out


def meme(img):
    """Caption bars above and below (classic meme / social repost)."""
    w, h = img.size
    bar = int(h * 0.18)
    out = Image.new("RGB", (w, h + 2 * bar), (255, 255, 255))
    out.paste(_rgb(img), (0, bar))
    d = ImageDraw.Draw(out)
    f = _font(int(bar * 0.5))
    d.text((10, bar * 0.2), "WHEN THE AI EDIT", font=f, fill=(0, 0, 0))
    d.text((10, h + bar * 1.2), "HITS DIFFERENT", font=f, fill=(0, 0, 0))
    return out


def emoji_overlay(img, n=4, seed=0):
    out = _rgb(img).copy()
    w, h = out.size
    d = ImageDraw.Draw(out)
    rng = np.random.default_rng(seed)
    for _ in range(n):
        s = int(min(w, h) * rng.uniform(0.08, 0.16))
        x, y = int(rng.integers(0, w - s)), int(rng.integers(0, h - s))
        d.ellipse((x, y, x + s, y + s), fill=(255, 205, 0), outline=(0, 0, 0), width=2)
        d.ellipse((x + s * .28, y + s * .3, x + s * .4, y + s * .45), fill=(0, 0, 0))
        d.ellipse((x + s * .6, y + s * .3, x + s * .72, y + s * .45), fill=(0, 0, 0))
        d.arc((x + s * .25, y + s * .4, x + s * .75, y + s * .8), 20, 160, fill=(0, 0, 0), width=2)
    return out


def overlay_on(img, background=None, scale=0.6, seed=0):
    """Paste the image (scaled) onto another picture: composites / collages."""
    w, h = img.size
    rng = np.random.default_rng(seed)
    if background is None:
        bg = Image.fromarray(rng.integers(0, 255, (h // 8, w // 8, 3), dtype=np.uint8)).resize(
            (w, h), Image.BICUBIC)
    else:
        bg = _rgb(background).resize((w, h))
    small = _rgb(img).resize((int(w * scale), int(h * scale)), Image.BICUBIC)
    x = int(rng.integers(0, w - small.width + 1))
    y = int(rng.integers(0, h - small.height + 1))
    bg = bg.copy()
    bg.paste(small, (x, y))
    return bg


# ------------------------------------------------------------- composite pipelines
def screenshot(img):
    """Border + resize + low-quality JPEG, like a quick screenshot."""
    w, h = img.size
    framed = ImageOps.expand(_rgb(img), border=max(6, w // 40), fill=(245, 245, 245))
    return jpeg(framed.resize((int(w * 0.8), int(h * 0.8)), Image.BILINEAR), 55)


def phone_screenshot(img):
    """Image shown inside an app UI: status bar, toolbar, padding, then JPEG."""
    w, h = img.size
    W = int(w * 1.15)
    H = int(h * 1.6)
    out = Image.new("RGB", (W, H), (18, 18, 18))
    d = ImageDraw.Draw(out)
    d.rectangle((0, 0, W, int(H * 0.06)), fill=(0, 0, 0))
    d.text((12, 6), "12:41      5G  87%", fill=(255, 255, 255), font=_font(max(10, H // 50)))
    d.text((12, int(H * 0.09)), "username  ·  Follow", fill=(240, 240, 240), font=_font(max(10, H // 40)))
    out.paste(_rgb(img), ((W - w) // 2, int(H * 0.17)))
    d.text((12, int(H * 0.17) + h + 12), "1,204 likes   88 comments", fill=(240, 240, 240), font=_font(max(10, H // 40)))
    return jpeg(out.resize((int(W * 0.75), int(H * 0.75)), Image.BILINEAR), 70)


def social_media(img):
    """Typical upload pipeline: resize to 1080 px width, sharpen, JPEG q75."""
    w, h = img.size
    s = 1080 / max(w, h)
    out = _rgb(img).resize((int(w * s), int(h * s)), Image.LANCZOS)
    return jpeg(sharpen(out), 75)


def chain_heavy(img, seed=0):
    """Several platform hops: crop 90% -> filter -> resize -> JPEG -> repost JPEG."""
    out = crop_random(img, 0.9, seed)
    out = instagram_filter(out)
    out = resize(out, 0.6)
    out = jpeg(out, 60)
    return jpeg(text_overlay(out, seed=seed), 50)


# --------------------------------------------------------------------- registry
SUITE = {
    # family: [(label, fn)]
    "none": [("none", lambda i, s=0: i)],
    "JPEG": [(f"JPEG q{q}", (lambda q: lambda i, s=0: jpeg(i, q))(q)) for q in (90, 70, 50, 30, 10)],
    "WebP": [("WebP q30", lambda i, s=0: webp(i, 30))],
    "resize": [(f"resize {int(f*100)}%", (lambda f: lambda i, s=0: resize(i, f))(f)) for f in (0.75, 0.5, 0.25)],
    "blur": [(f"blur r{r}", (lambda r: lambda i, s=0: blur(i, r))(r)) for r in (1, 2, 4)],
    "noise": [(f"noise ±{a}", (lambda a: lambda i, s=0: noise(i, a, s))(a)) for a in (8, 16, 32)],
    "brightness": [(f"brightness x{f}", (lambda f: lambda i, s=0: brightness(i, f))(f)) for f in (1.3, 0.6)],
    "contrast": [("contrast x1.5", lambda i, s=0: contrast(i, 1.5))],
    "colour": [("grayscale", lambda i, s=0: saturation(i, 0.0)),
               ("gamma 1.8", lambda i, s=0: gamma(i, 1.8)),
               ("vintage filter", lambda i, s=0: instagram_filter(i))],
    "crop": [(f"crop {int(f*100)}% (random)", (lambda f: lambda i, s=0: crop_random(i, f, s))(f))
             for f in (0.9, 0.8, 0.7, 0.6, 0.5)],
    "rotate": [(f"rotate {d}°", (lambda d: lambda i, s=0: rotate(i, d))(d)) for d in (5, 15)]
              + [("rotate 90°", lambda i, s=0: rotate90(i))],
    "flip": [("mirror", lambda i, s=0: hflip(i))],
    "aspect": [("stretch 1.4x", lambda i, s=0: stretch(i, 1.4)), ("pad 20%", lambda i, s=0: pad(i))],
    "overlay": [("text overlay", lambda i, s=0: text_overlay(i, seed=s)),
                ("emoji stickers", lambda i, s=0: emoji_overlay(i, seed=s)),
                ("meme caption", lambda i, s=0: meme(i)),
                ("pasted into collage 60%", lambda i, s=0: overlay_on(i, scale=0.6, seed=s))],
    "pipeline": [("screenshot", lambda i, s=0: screenshot(i)),
                 ("phone screenshot", lambda i, s=0: phone_screenshot(i)),
                 ("social-media upload", lambda i, s=0: social_media(i)),
                 ("multi-hop repost", lambda i, s=0: chain_heavy(i, s))],
}

SUITE_FLAT = {label: (family, fn) for family, items in SUITE.items() for label, fn in items}

# short list for the demo UI
ATTACKS = {
    "none": lambda i: i,
    "JPEG q40": jpeg,
    "resize 50%": resize_half,
    "blur": blur,
    "brightness +30%": brightness,
    "noise": noise,
    "crop 85%": crop_center,
    "crop 60% (no rescale)": lambda i: crop_center(i, 0.6, rescale=False),
    "rotate 15°": lambda i: rotate(i, 15),
    "mirror": hflip,
    "text overlay": text_overlay,
    "meme caption": meme,
    "screenshot": screenshot,
    "phone screenshot": phone_screenshot,
    "multi-hop repost": chain_heavy,
}
