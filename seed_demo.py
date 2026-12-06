"""Build the demo registry (3-generation lineages + a multi-parent composite) and
the sample query images.

    python seed_demo.py                       # real SD lineages if available, else synthetic
    python seed_demo.py --synthetic           # synthetic images (no downloads)
    python seed_demo.py --images folder       # your own images as roots (edits are simulated)
    python seed_demo.py --no-watermark        # skip TrustMark (faster)

Demo identities and passphrases (private keys are encrypted with these):
    Registry operator ........ operator-demo   (env PROVENANCE_OPERATOR_PASSPHRASE)
    StableDiffusion-Service .. sd-demo
    Alice (artist) ........... alice-demo
    Bob (remixer) ............ bob-demo
"""
import argparse
import io
import json
import os
import shutil
from pathlib import Path

from PIL import Image

from provenance import attacks, synth, watermark
from provenance.crypto import Identity
from provenance.registry import Registry, make_action

ROOT = Path(__file__).parent
DATA = ROOT / "data"
SAMPLES = ROOT / "samples"
REAL = ROOT / "external" / "real_lineages"
DDB = ROOT / "external" / "diffusiondb" / "part1"
KEYS = DATA / "keys"

OPERATOR_PASS = os.environ.get("PROVENANCE_OPERATOR_PASSPHRASE", "operator-demo")
DEMO_PASSPHRASES = {"StableDiffusion-Service": "sd-demo", "Alice (artist)": "alice-demo",
                    "Bob (remixer)": "bob-demo"}


def load_operators():
    """Operator keys (registry authority + log) from data/keys, or None if absent."""
    try:
        return (Identity.load("Registry Authority", KEYS, OPERATOR_PASS),
                Identity.load("Transparency Log", KEYS, OPERATOR_PASS))
    except Exception:
        return None


def open_registry(**kw) -> Registry:
    reg = Registry(DATA, **kw)
    ops = load_operators()
    if ops:
        reg.attach_operators(*ops)
    return reg


def _real_lineages(n):
    dirs = sorted(d for d in REAL.glob("*") if (d / "meta.json").exists())[:n]
    out = []
    for d in dirs:
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        out.append({g: Image.open(d / f"{g}.png").convert("RGB") for g in ("root", "child", "grand", "extra")}
                   | {"meta": meta})
    return out


def _synthetic_lineages(n, images=None):
    out = []
    roots = ([Image.open(f).convert("RGB").resize((512, 512)) for f in images[:n]] if images
             else [synth.base_image(s).resize((512, 512), Image.BICUBIC) for s in range(n)])
    for i, r in enumerate(roots):
        c = synth.derive(r, 100 + i).resize((512, 512))
        g = synth.derive(c, 200 + i).resize((512, 512))
        out.append({"root": r, "child": c, "grand": g, "extra": synth.derive(g, 999).resize((512, 512)),
                    "meta": {}})
    return out


def composite(a: Image.Image, b: Image.Image) -> Image.Image:
    """A collage of two parents: left half of a, right half of b, soft seam."""
    w, h = a.size
    b = b.resize((w, h))
    out = a.copy()
    out.paste(b.crop((w // 2, 0, w, h)), (w // 2, 0))
    return out


def seed(roots: int = 5, images: str | None = None, synthetic: bool = False,
         add_watermark: bool = True) -> int:
    """(Re)create data/ and samples/. Returns the number of registered nodes."""
    shutil.rmtree(DATA, ignore_errors=True)
    shutil.rmtree(SAMPLES, ignore_errors=True)
    SAMPLES.mkdir(parents=True)
    authority = Identity.create("Registry Authority", KEYS, OPERATOR_PASS)
    log_op = Identity.create("Transparency Log", KEYS, OPERATOR_PASS)
    reg = Registry.create(DATA, authority, log_op)
    add_watermark = add_watermark and reg.use_watermark
    people = {name: Identity.create(name, KEYS, pw) for name, pw in DEMO_PASSPHRASES.items()}
    for name, ident in people.items():
        reg.enroll(name, ident.public_hex)
    gen_ai, alice, bob = people["StableDiffusion-Service"], people["Alice (artist)"], people["Bob (remixer)"]

    real = not synthetic and not images and REAL.exists() and any(REAL.glob("*/meta.json"))
    if real:
        lineages = _real_lineages(roots)
    else:
        files = (sorted(p for p in Path(images).iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
                 if images else None)
        lineages = _synthetic_lineages(roots, files)

    leaves = []
    for i, L in enumerate(lineages):
        meta = L["meta"]
        steps = {s["generation"]: s for s in meta.get("steps", [])}
        model = meta.get("model", "synthetic")
        r = reg.register(L["root"], gen_ai, parents=[], note=f"prompt #{i}", add_watermark=add_watermark,
                         action=make_action("text-to-image", [], model="stable-diffusion-v1",
                                            prompt=meta.get("source_prompt", f"prompt #{i}")[:200]))
        s = steps.get("child", {})
        c = reg.register(L["child"], alice, parents=[r], note="artist retouch", add_watermark=add_watermark,
                         action=make_action("img2img edit", [r], model=model, prompt=s.get("edit", ""),
                                            seed=s.get("seed"), strength=s.get("strength")))
        s = steps.get("grand", {})
        g = reg.register(L["grand"], bob, parents=[c], note="remix of Alice's edit",
                         add_watermark=add_watermark,
                         action=make_action("style remix", [c], model=model, prompt=s.get("edit", ""),
                                            seed=s.get("seed"), strength=s.get("strength")))
        leaves.append((g, L))

    # a multi-parent node: Bob's collage of two different lineages
    g0, g1 = leaves[0][0], leaves[1][0]
    comp = composite(reg.image(g0), reg.image(g1))
    reg.register(comp, bob, parents=[g0, g1], note="collage of two remixes", add_watermark=add_watermark,
                 action=make_action("collage", [g0, g1]))

    # ------------------------------------------------------------ samples
    gid, L = leaves[0]
    g = reg.image(gid)                       # the published (watermarked) version
    g.save(SAMPLES / "01_exact_original.png")
    attacks.screenshot(g).save(SAMPLES / "02_screenshot.jpg")
    attacks.jpeg(attacks.resize_half(g), 35).save(SAMPLES / "03_compressed_resized.jpg")
    attacks.brightness(attacks.blur(g)).save(SAMPLES / "04_blur_and_brightness.png")
    (L["extra"] if real else synth.derive(g, 999)).save(SAMPLES / "05_NEW_unregistered_AI_edit.png")
    unrelated = (Image.open(sorted(DDB.glob("*.png"))[-1]).convert("RGB") if real and DDB.exists()
                 else synth.base_image(12345))
    unrelated.save(SAMPLES / "06_unrelated_image.png")
    attacks.crop_random(g, 0.6, 3).save(SAMPLES / "07_heavy_crop.png")
    exif = Image.Exif()
    exif[0x013B] = "Bob (remixer)"            # Artist
    exif[0x0131] = "style remix"           # Software
    exif[0x010E] = "AI-generated derivative"  # ImageDescription
    g.save(SAMPLES / "08_with_metadata.jpg", quality=95, exif=exif)
    attacks.phone_screenshot(g).save(SAMPLES / "09_phone_screenshot.jpg")
    attacks.meme(g).save(SAMPLES / "10_meme.jpg")
    attacks.rotate(attacks.hflip(g), 10).save(SAMPLES / "11_mirrored_rotated.png")
    try:
        from provenance.c2pa_export import export_c2pa
        (SAMPLES / "12_with_c2pa_credentials.jpg").write_bytes(export_c2pa(reg, gid, DATA / "certs"))
    except Exception as e:  # c2pa-python not installed
        print("C2PA sample skipped:", e)
    try:
        from provenance import config
        from provenance.adversarial import evade_pdq
        adv = evade_pdq(g, config.PDQ_MATCH + 1, 32.0)
        adv["image"].save(SAMPLES / "13_adversarial_pdq_evasion.png")
    except Exception as e:
        print("adversarial sample skipped:", e)
    return len(reg.nodes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", help="folder of images to use as root assets")
    ap.add_argument("--roots", type=int, default=5)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--no-watermark", action="store_true")
    args = ap.parse_args()
    n = seed(args.roots, args.images, args.synthetic, not args.no_watermark)
    print(f"Registered {n} nodes ({args.roots} lineages x 3 generations + 1 collage).")
    print(f"Sample query images written to {SAMPLES}")


if __name__ == "__main__":
    main()
