"""Build a demo registry (3-generation lineages) and the sample query images.

    python seed_demo.py                 # synthetic images
    python seed_demo.py --images folder # use your own (e.g. Stable Diffusion) images as roots
"""
import argparse
import shutil
from pathlib import Path

from PIL import Image

from provenance import attacks, synth
from provenance.crypto import Identity
from provenance.registry import Registry

ROOT = Path(__file__).parent
DATA = ROOT / "data"
SAMPLES = ROOT / "samples"


def seed(roots: int = 5, images: str | None = None) -> int:
    """(Re)create data/ and samples/. Returns number of registered nodes."""
    shutil.rmtree(DATA, ignore_errors=True)
    shutil.rmtree(SAMPLES, ignore_errors=True)
    SAMPLES.mkdir(parents=True)
    reg = Registry(DATA)
    keys = DATA / "keys"
    gen_ai = Identity("StableDiffusion-Service", keys)
    alice = Identity("Alice (artist)", keys)
    bob = Identity("Bob (remixer)", keys)

    if images:
        files = sorted(p for p in Path(images).iterdir()
                       if p.suffix.lower() in {".png", ".jpg", ".jpeg"})[:roots]
        root_imgs = [Image.open(f).convert("RGB").resize((256, 256)) for f in files]
    else:
        root_imgs = [synth.base_image(s) for s in range(roots)]

    leaves = []
    for i, root_img in enumerate(root_imgs):
        r = reg.register(root_img, gen_ai, "text-to-image", None, f"prompt #{i}")
        c = synth.derive(root_img, 100 + i)
        cid = reg.register(c, alice, "inpainting edit", r, "artist retouch")
        g = synth.derive(c, 200 + i)
        gid = reg.register(g, bob, "style remix", cid, "remix of Alice's edit")
        leaves.append((gid, g))

    gid, g = leaves[0]
    g.save(SAMPLES / "01_exact_original.png")
    attacks.screenshot(g).save(SAMPLES / "02_screenshot.jpg")
    attacks.jpeg(attacks.resize_half(g), 35).save(SAMPLES / "03_compressed_resized.jpg")
    attacks.brightness(attacks.blur(g)).save(SAMPLES / "04_blur_and_brightness.png")
    synth.derive(g, 999).save(SAMPLES / "05_NEW_unregistered_AI_edit.png")
    synth.base_image(12345).save(SAMPLES / "06_unrelated_image.png")
    attacks.crop_center(g, 0.7).save(SAMPLES / "07_heavy_crop_limitation.png")

    # image carrying real EXIF metadata, to contrast with the stripped copies
    exif = Image.Exif()
    exif[0x013B] = "Bob (remixer)"            # Artist
    exif[0x0131] = "style remix v1"           # Software
    exif[0x010E] = "AI-generated derivative"  # ImageDescription
    g.save(SAMPLES / "08_with_metadata.jpg", quality=95, exif=exif)
    return len(reg.nodes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", help="folder of images to use as root assets")
    ap.add_argument("--roots", type=int, default=5)
    args = ap.parse_args()
    n = seed(args.roots, args.images)
    print(f"Registered {n} nodes ({args.roots} lineages x 3 generations).")
    print(f"Sample query images written to {SAMPLES}")


if __name__ == "__main__":
    main()
