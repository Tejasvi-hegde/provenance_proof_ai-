"""Build REAL AI-edited lineages for the benchmark (CPU is fine, GPU is faster).

Roots are real Stable Diffusion images from DiffusionDB (CC0). Each root is
edited twice with SD-Turbo img2img (child, grandchild), plus one extra edit of
the grandchild that is never registered (to test parent recovery).

    python scripts/make_real_derivatives.py --src external/diffusiondb/part1 \
        --out external/real_lineages --n 150

Output: <out>/<k>/{root,child,grand,extra}.png and <out>/<k>/meta.json
"""
import argparse
import json
import random
import time
from pathlib import Path

import torch
from PIL import Image

EDITS = [
    "oil painting style", "watercolor painting", "at night, moonlight",
    "covered in snow, winter", "cyberpunk neon colors", "pencil sketch",
    "golden hour sunset lighting", "studio ghibli anime style",
    "vintage photograph, sepia", "pop art, bold colors", "foggy, misty atmosphere",
    "autumn, orange leaves", "underwater scene", "stained glass style",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="external/diffusiondb/part1")
    ap.add_argument("--out", default="external/real_lineages")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from diffusers import AutoPipelineForImage2Image
    torch.set_num_threads(max(1, torch.get_num_threads()))
    pipe = AutoPipelineForImage2Image.from_pretrained(
        "stabilityai/sd-turbo", variant="fp16", torch_dtype=torch.float32)
    pipe.set_progress_bar_config(disable=True)

    src = Path(args.src)
    prompts = {}
    for j in src.glob("*.json"):
        prompts.update(json.loads(j.read_text(encoding="utf-8")))
    files = sorted(p for p in src.iterdir() if p.suffix.lower() in {".png", ".jpg", ".webp"})
    rng = random.Random(args.seed)
    rng.shuffle(files)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    def edit(img, base_prompt, edit_text, strength, seed):
        g = torch.Generator().manual_seed(seed)
        # SD-Turbo: steps * strength must be >= 1
        return pipe(prompt=f"{base_prompt}, {edit_text}"[:300], image=img,
                    num_inference_steps=4, strength=strength, guidance_scale=0.0,
                    generator=g).images[0]

    done = 0
    for k, f in enumerate(files):
        if done >= args.n:
            break
        d = out / f"{k:04d}"
        if (d / "meta.json").exists():
            done += 1
            continue
        t0 = time.time()
        root = Image.open(f).convert("RGB").resize((args.size, args.size), Image.LANCZOS)
        base = prompts.get(f.name, {}).get("p", "an image")
        steps = []
        cur, imgs = root, {"root": root}
        for gen in ("child", "grand", "extra"):
            e = rng.choice(EDITS)
            s = round(rng.uniform(0.3, 0.6), 2)
            seed = rng.randrange(2**31)
            cur = edit(cur, base, e, s, seed)
            imgs[gen] = cur
            steps.append({"generation": gen, "edit": e, "strength": s, "seed": seed})
        d.mkdir(exist_ok=True)
        for name, im in imgs.items():
            im.save(d / f"{name}.png")
        (d / "meta.json").write_text(json.dumps({
            "source": f.name, "source_prompt": base,
            "model": "stabilityai/sd-turbo", "pipeline": "img2img", "steps": steps},
            indent=1), encoding="utf-8")
        done += 1
        print(f"[{done}/{args.n}] {f.name} {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
