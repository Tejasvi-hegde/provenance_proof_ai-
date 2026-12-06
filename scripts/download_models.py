"""Download the optional model and the real-image dataset into external/.

    python scripts/download_models.py            # SSCD model (~100 MB)
    python scripts/download_models.py --data     # + DiffusionDB part 1 (~630 MB, 1000 SD images, CC0)

Then build real AI-edited lineages for the benchmark (CPU: ~1 min per lineage):
    python scripts/make_real_derivatives.py --n 100
TrustMark downloads its own model on first use; SD-Turbo is fetched by diffusers.
"""
import argparse
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SSCD_URL = "https://dl.fbaipublicfiles.com/sscd-copy-detection/sscd_disc_mixup.torchscript.pt"
DDB_URL = "https://huggingface.co/datasets/poloclub/diffusiondb/resolve/main/images/part-000001.zip"


def fetch(url, dest: Path):
    if dest.exists():
        print(f"exists: {dest}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {url}")
    tmp = dest.with_suffix(dest.suffix + ".part")

    def hook(n, bs, total):
        if total > 0 and n % 200 == 0:
            sys.stdout.write(f"\r  {min(100, n * bs * 100 // total)}%")
            sys.stdout.flush()
    urllib.request.urlretrieve(url, tmp, hook)
    tmp.rename(dest)
    print(f"\r  saved {dest}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", action="store_true", help="also download DiffusionDB part 1")
    a = ap.parse_args()
    fetch(SSCD_URL, ROOT / "external" / "models" / "sscd_disc_mixup.torchscript.pt")
    if a.data:
        z = ROOT / "external" / "diffusiondb" / "part-000001.zip"
        fetch(DDB_URL, z)
        out = z.parent / "part1"
        if not out.exists():
            with zipfile.ZipFile(z) as f:
                # images + one JSON of prompts only; refuse anything with a path
                names = [n for n in f.namelist() if "/" not in n and "\\" not in n
                         and n.rsplit(".", 1)[-1].lower() in {"png", "webp", "jpg", "json"}]
                f.extractall(out, members=names)
            print(f"extracted {len(names)} files to {out}")


if __name__ == "__main__":
    main()
