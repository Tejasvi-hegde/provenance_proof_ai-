# Provenance Proofs for AI-Generated Derivative Content (prototype)

Image-only prototype that tracks Parent → Child → Grandchild lineage of AI-edited
images **even after metadata is stripped**.

## Pipeline
1. **Sign & register** – SHA-256 content hash + manifest (creator, tool, parent id), signed with Ed25519.
2. **Robust fingerprint** – 256-bit DCT perceptual hash (PDQ-style) survives compression / resize / screenshots.
3. **Lineage DAG** – `node_id = SHA-256(manifest)` and the manifest contains the parent id, so altering any ancestor invalidates every descendant (Merkle-DAG).
4. **Verify** – any image → nearest registered asset → cryptographic verification of the whole ancestor chain.
5. **Evaluate** – attack benchmark (`evaluate.py`).

## Run
```
pip install -r requirements.txt
python seed_demo.py          # builds data/ registry and samples/ query images
python evaluate.py           # writes results/
streamlit run app.py         # interactive demo
```
Use real AI images: `python seed_demo.py --images path\to\folder`.

## Not yet implemented (future work)
DINOv2 embeddings (better crop robustness), invisible watermarking (Stable Signature / Tree-Ring),
zero-knowledge membership proofs, C2PA manifest export.
