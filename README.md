# Provenance Proofs for AI-Generated Derivative Content

Tracks **Parent → Child → Grandchild** lineage of AI-edited images **even after metadata is
stripped** (screenshots, re-compression, crops, memes, re-uploads), and cryptographically
proves who made each generation, in a registry that cannot be quietly rewritten.

It is an open, measured implementation of the C2PA "durable Content Credentials" idea
(signed manifest + watermark + fingerprint + lookup service), extended with lineage
awareness, an anti-laundering registration policy and a transparency log.
See [docs/STANDARDS.md](docs/STANDARDS.md).

> **Status:** the security layer, soft bindings, C2PA export and lookup API are complete
> and covered by the test suite. Final benchmark numbers on the real-image dataset have not been
> generated yet; see [results/results.md](results/results.md) for how to produce them.

## How it works

```
register ──► identity check ──► policy check ──► watermark ──► sign ──► transparency log
             (certified key     (no laundering,   (TrustMark,    (Ed25519   (RFC 9162 Merkle
              + passphrase)      parents must      40-bit id)     manifest)  tree, signed heads)
                                 resemble image)

verify any image ──► exact hash? ──► watermark id? ──► PDQ (+8 dihedral) / SSCD ──► ORB keypoints
                                                        nearest neighbours           (fallback for crops)
                 ──► matched node ──► verify the whole ancestor DAG:
                     manifest hash · signature · certified identity · log inclusion · ordering · pixels
```

| Layer | What | Where |
|---|---|---|
| Identity | Registry authority certifies *name → public key*; keys are passphrase-encrypted; revocation | `provenance/trust.py`, `crypto.py` |
| Integrity | `node_id = SHA-256(manifest)`; manifests list parents (multi-parent DAG) | `provenance/registry.py` |
| History | Append-only Merkle log, inclusion + consistency proofs, auditor check | `provenance/tlog.py` |
| Policy | Refuses laundering, fake parent claims, duplicates | `Registry._check_policy` |
| Soft bindings | PDQ (Meta), SSCD learned descriptor (Meta, CVPR 2022), ORB+RANSAC, TrustMark watermark (Adobe) | `fingerprint.py`, `descriptors.py`, `localmatch.py`, `watermark.py` |
| Standards | Real signed C2PA manifests with nested `parentOf` ingredients; C2PA Soft Binding Resolution API | `provenance/c2pa_export.py`, `api.py` |
| Evaluation | Real SD edits, 41 transformations, val/test split, baselines, CIs, adversarial study | `evaluate.py`, [docs/EVALUATION.md](docs/EVALUATION.md) |

What it defends against, and what it does not: [docs/THREAT_MODEL.md](docs/THREAT_MODEL.md).

## Project structure

```
app.py                 Streamlit demo (9 tabs)
api.py                 HTTP lookup service (C2PA Soft Binding Resolution API)
seed_demo.py           Builds the demo registry (data/) and sample query images (samples/)
evaluate.py            Benchmark -> results/
provenance/
  crypto.py            Ed25519 identities (encrypted keys, safe file names)
  trust.py             Registry authority, identity certificates, revocation
  tlog.py              RFC 9162 transparency log
  registry.py          Registry, policy, lineage DAG, verification, identification
  fingerprint.py       PDQ + baselines (aHash, dHash, pHash, DCT-256)
  descriptors.py       SSCD learned copy-detection descriptor (optional, torch)
  localmatch.py        ORB keypoints + RANSAC verification
  watermark.py         TrustMark watermark (optional)
  index.py             Vectorised / FAISS search indexes
  attacks.py           41 image transformations
  adversarial.py       White-box evasion attack on PDQ
  c2pa_export.py       C2PA export / import (c2pa-python)
  config.py            Thresholds (loaded from results/calibration.json)
  synth.py             Synthetic images (tests, no-download mode)
scripts/
  download_models.py          SSCD model + DiffusionDB images
  make_real_derivatives.py    SD-Turbo img2img lineages for the benchmark
tests/                 pytest suite: every attack in the threat model
docs/                  THREAT_MODEL.md, EVALUATION.md, STANDARDS.md
data/ samples/ results/
```

## Setup

Python 3.10+ (developed on 3.14).

```powershell
git clone https://github.com/Tejasvi-hegde/provenance_proof_ai-.git
cd provenance_proof_ai-
python -m venv .venv
.venv\Scripts\activate                 # macOS/Linux: source .venv/bin/activate

# core (no torch): PDQ + keypoints, registry, log, C2PA, UI, API, tests
pip install -r requirements.txt

# full: + SSCD descriptor + TrustMark watermark + SD-Turbo (CPU wheels)
$env:PYTHONUTF8=1                      # Windows only, needed to install trustmark
pip install -r requirements-full.txt --extra-index-url https://download.pytorch.org/whl/cpu
python scripts/download_models.py      # SSCD model (~100 MB)
```

The system runs with whatever is installed: without torch the SSCD and watermark
layers switch off and PDQ + keypoints are used.

## Usage

### Demo
```
python seed_demo.py        # once after cloning: creates the (encrypted) demo keys
streamlit run app.py       # http://localhost:8501
```
The committed `data/` can be *verified* without keys. Registering needs keys, which are
git-ignored, so run `seed_demo.py` (or *Reset demo data* in the sidebar) once.

| Identity | Passphrase |
|---|---|
| Registry operator | `operator-demo` (env `PROVENANCE_OPERATOR_PASSPHRASE`) |
| StableDiffusion-Service | `sd-demo` |
| Alice (artist) | `alice-demo` |
| Bob (remixer) | `bob-demo` |

| Tab | What it shows |
|---|---|
| 1. Verify an image | Upload/pick an image, recover its registered source with all evidence, verify the whole lineage |
| 2. Attack lab | Apply transformations and watch PDQ, SSCD and the verdict |
| 3. Metadata vs C2PA vs ours | EXIF and C2PA vanish after a screenshot; soft bindings still work |
| 4. Browse lineages | The DAG, including a multi-parent collage, with manifests |
| 5. Register | Sign as an enrolled identity; laundering / fake-parent attempts are refused |
| 6. Tamper test | Six attacks on a throw-away copy of the registry, including re-signing a record with an attacker key |
| 7. Transparency log | Signed tree head, inclusion proofs, consistency proofs |
| 8. C2PA export | Signed JPEG with the full lineage as nested C2PA ingredients |
| 9. Benchmark | Results and plots |

Sample queries in `samples/` include a screenshot, phone screenshot, meme, heavy crop,
mirrored+rotated copy, a file with real C2PA credentials, an unregistered new AI edit,
and an adversarially perturbed copy that evades PDQ.

### Lookup API
```
uvicorn api:app --port 8000            # interactive docs: http://localhost:8000/docs
curl -X POST --data-binary @samples/02_screenshot.jpg http://localhost:8000/matches/byContent
```

### Tests
```
pytest -q                 # ~50 tests; SSCD/TrustMark tests skip if not installed
pytest -q -m "not slow"   # skip model-dependent tests
```

### Benchmark
```
python scripts/download_models.py --data          # DiffusionDB part 1 (~630 MB)
python scripts/make_real_derivatives.py --n 100   # ~1-2 h on CPU
python evaluate.py                                # ~1 h on CPU; writes results/
python evaluate.py --dataset synthetic --quick    # 1-minute smoke test, no downloads
```

## Limitations

See [docs/THREAT_MODEL.md](docs/THREAT_MODEL.md) (residual risks) and
[docs/EVALUATION.md](docs/EVALUATION.md) (limits of the evaluation). In short:
- One registry authority and one log, with no external witnesses (split-view attacks are possible).
- "First to register wins": the registry cannot know who made an image before it was registered.
- Heavy creative edits of a registered image can pass as new work.
- Perceptual hashes can be attacked adversarially. Several independent bindings reduce the risk but do not remove it.
- Evaluated on Stable Diffusion images and SD-Turbo edits at small scale (600 references).
- Future work: witnessed logs, zero-knowledge proofs of permitted edits (VerITAS line of work), registered C2PA algorithm ids, generator-side watermarks (Stable Signature / Tree-Ring), video.
