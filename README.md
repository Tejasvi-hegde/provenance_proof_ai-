# Provenance Proofs for AI-Generated Derivative Content (prototype)

An image-only prototype that tracks **Parent → Child → Grandchild** lineage of AI-edited
images **even after metadata is stripped** (screenshots, re-compression, resizing, etc.),
and cryptographically proves the chain of custody.

## How it works

1. **Sign & register** – each image gets a SHA-256 content hash and a manifest
   (creator, tool, parent id), signed with the creator's Ed25519 key.
2. **Robust fingerprint** – a 256-bit DCT perceptual hash (PDQ-style) that survives
   compression, resizing, blur and screenshots.
3. **Lineage DAG** – `node_id = SHA-256(manifest)` and the manifest contains the parent id,
   so altering any ancestor invalidates every descendant (Merkle-DAG).
4. **Verify** – any query image is matched to the nearest registered asset, then the whole
   ancestor chain is cryptographically verified.
5. **Evaluate** – an attack benchmark (`evaluate.py`) measures retrieval accuracy.

## Project structure

```
app.py              Streamlit demo UI (7 tabs)
seed_demo.py        Builds the demo registry (data/) and sample query images (samples/)
evaluate.py         Attack benchmark -> results/
provenance/
  crypto.py         Ed25519 identities, signing, verification
  fingerprint.py    SHA-256 + DCT perceptual hash, Hamming distance
  registry.py       Registry, lineage DAG, chain verification, image identification
  attacks.py        Image transformations (JPEG, blur, crop, screenshot, ...)
  synth.py          Synthetic image generator / derivative simulator
data/               Registry (registry.json) and registered assets
samples/            Ready-made query images for the demo
results/            Benchmark output (results.md, results.json, plots)
```

## Requirements

- Python 3.10+ (developed on 3.14)
- Packages: `pillow`, `numpy`, `cryptography`, `streamlit`, `matplotlib`

## Setup

```powershell
# 1. Clone
git clone https://github.com/Tejasvi-hegde/provenance_proof_ai-.git
cd provenance_proof_ai-

# 2. (Recommended) create a virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

# 3. Install dependencies
pip install -r requirements.txt
```

## Usage

### 1. Build the demo data
```
python seed_demo.py
```
Creates 5 lineages × 3 generations in `data/` and writes query images to `samples/`.
**Run this once after cloning**: private signing keys are not committed to the repo
(`data/keys/` is git-ignored), so this regenerates the keys and a consistent registry.
It deletes and recreates `data/` and `samples/` each time.

Options:
```
python seed_demo.py --images path\to\folder   # use your own images (PNG/JPG) as root assets
python seed_demo.py --roots 10                # number of lineages
```

### 2. Run the interactive demo
```
streamlit run app.py
```
Opens at http://localhost:8501. Tabs:

| Tab | What it does |
|---|---|
| 1. Verify an image | Upload an image (or pick a sample); recovers its source and verifies the lineage |
| 2. Attack lab | Apply transformations and see whether provenance is still recovered |
| 3. Metadata vs ours | Compares fragile EXIF metadata with the fingerprint approach |
| 4. Browse lineages | Explore registered Parent → Child → Grandchild chains |
| 5. Register derivative | Add a new derivative to an existing lineage |
| 6. Tamper test | Forge an attribution and watch verification fail |
| 7. Benchmark | View/re-run the benchmark |

Use *Reset demo data* in the sidebar to restore the original registry.

### 3. Run the benchmark
```
python evaluate.py
```
Writes `results/results.md`, `results/results.json` and plots (`robustness.png`, `threshold.png`).

## Results (30 lineages × 3 generations = 90 nodes)

| Transformation | Correct node retrieved (top-1) |
|---|---|
| none | 100.0% |
| JPEG q40 | 100.0% |
| resize 50% | 100.0% |
| blur | 100.0% |
| brightness +30% | 96.7% |
| noise | 100.0% |
| crop 85% | 58.9% |
| screenshot | 88.9% |

- Unregistered AI edit → correct parent recovered: **96.7%**
- Match threshold 90/256 bits: true-match rate **88.6%**, false-match rate on unrelated images **0.0%**
- Forged-attribution tampering detected: **yes**

Heavy cropping is a known limitation of a global perceptual hash.

## Limitations / future work

- DINOv2 embeddings (better crop robustness)
- Invisible watermarking (Stable Signature / Tree-Ring)
- Zero-knowledge membership proofs
- C2PA manifest export
- Prototype only: keys are stored as local files and the registry is a local JSON file.
