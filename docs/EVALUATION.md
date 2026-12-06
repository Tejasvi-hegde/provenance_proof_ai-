# Evaluation methodology

`python evaluate.py` reproduces every number in `results/results.md`. This page explains
what is measured and why.

## Design principles

| Principle | How |
|---|---|
| Realistic data | **Real AI-generated images**: Stable Diffusion outputs from DiffusionDB (CC0), edited with **SD-Turbo img2img** (strength 0.3–0.6, 14 edit prompts). Synthetic data (`--dataset synthetic`) exists only for quick runs with no downloads. It is not used for reported numbers, because a learned descriptor rates unrelated synthetic images as about 60% similar. |
| No tuning on test data | Lineages are split **40% validation / 60% test**. Every threshold is chosen on validation; every reported number is on test. |
| False matches measured properly | **Pair-level false-match rate** over millions of different-lineage pairs, plus a query-level rate on 400 unregistered real distractor images under 6 transformations, all with confidence intervals. |
| Report what the system decides | Primary metric = correct **and** accepted by the calibrated threshold. Top-1 without a threshold is also stored. |
| Broad, graded transformations | **41 transformations in 15 families**, graded from mild to severe: JPEG q90–q10, WebP, resize 75–25%, blur, noise, brightness, contrast, grayscale, gamma, vintage filter, random crops 90–50% (not rescaled), rotations 5°/15°/90°, mirror, aspect stretch, padding, text overlay, emoji stickers, meme caption bars, pasted into a collage, screenshot, phone-app screenshot, social-media upload, multi-hop repost. |
| Uncertainty | 95% CIs everywhere. **Cluster bootstrap over lineages**, because queries from the same lineage are not independent; Wilson intervals for false-match rates. |
| Baselines | aHash-64, dHash-64, pHash-64, DCT-256, PDQ, PDQ+dihedral, SSCD, full system. |
| Cost | Query latency at 10³–10⁶ registered assets; per-image cost of each component. |
| System-level questions | Laundering, parent claims, watermark robustness and adversarial evasion are all measured (below). |

## Data

```
DiffusionDB part 1 (1000 SD images, 512x512, with prompts)
 ├─ 100 roots ──SD-Turbo img2img──▶ child ──img2img──▶ grandchild ──img2img──▶ extra (never registered)
 ├─ 300 other images: registered as unrelated references (make retrieval harder)
 └─ 400 other images: never registered, used as negative queries
```

`scripts/make_real_derivatives.py` builds the lineages (seeded, reproducible; edit prompt,
strength and seed are stored in each `meta.json`). On a CPU this takes about a minute per
lineage.

**Reference set:** 100 × 3 lineage nodes + 300 unrelated = 600 registered images.

**Queries:**
- every lineage node × 41 transformations (12,300 queries; random transformations are seeded per query),
- every unregistered "extra" edit, clean and after a social-media upload (200),
- every distractor × {none, JPEG q50, random crop 70%, screenshot, meme, mirror} (2,400 negatives).

## Methods

| Method | Score |
|---|---|
| aHash / dHash / pHash (64-bit), DCT-256, PDQ | −Hamming distance |
| PDQ+dihedral | −min Hamming distance over the 8 rotations/mirrorings of the query |
| SSCD | cosine similarity of 512-d descriptors |
| **Full system** | match if PDQ+dihedral ≤ T₁ **or** SSCD ≥ T₂; if neither matches any candidate, ORB keypoints + RANSAC are checked on the top candidates (match if inliers ≥ T₃). Ranking by 0.75·SSCD + 0.25·(1 − d/128). This is a vectorised replica of `Registry.identify()`; an end-to-end check confirms that agreement on a random sample of queries. |

## Calibration (validation split only)

- **T₁, T₂ and the baselines' thresholds**: the score at which the pair-level false-match rate over different-lineage pairs is 10⁻⁵.
- **T₃ (keypoint inliers)**: above the 99.9th percentile of inlier counts between a query and wrong-lineage candidates.
- **Parent-claim thresholds**: at most 1% of fake parent claims accepted (a node paired with a random unrelated node).

The chosen values are written to `results/calibration.json`, which `provenance/config.py`
loads automatically. The deployed system therefore uses exactly the benchmark's thresholds.

## Metrics

- **Correct node** (primary): the top-1 result is the exact registered node, *and* it passes the threshold.
- **Correct lineage**: the top-1 result is any node of the right lineage and passes the threshold. This is the right metric for "where does this come from?", because parent, child and grandchild can look nearly identical.
- **Query FPR**: fraction of unregistered distractor queries that the method wrongly matches to something.
- **Pair FPR**: fraction of (query, different-lineage reference) pairs scoring above threshold. This rate is independent of registry size; the expected number of false candidates per query is roughly N × pair FPR (threat R6).
- **µAP**: micro average precision as in the 2021 Image Similarity Challenge, using one prediction per query over positive and negative queries.
- **TPR @ FPR**: from the pair-level ROC curve (`results/roc_real.png`).
- **Generation confusion**: true versus predicted generation among correct-lineage matches.
- **Parent recovery**: for the unregistered extra edit, how often the top-1 result is its true parent (the grandchild).
- **Parent-claim check**: genuine claims accepted versus fake claims accepted.
- **Laundering**: attacked copies and real AI edits submitted as new roots: % refused. Genuinely new images: % wrongly refused.
- **Watermark**: TrustMark id decoded correctly after 18 transformations; spoofed watermarks accepted.
- **Adversarial**: white-box DCT attack against PDQ, constrained to PSNR ≥ 32 dB. Reports % evaded, and whether SSCD and the watermark still detect the evaded images.

## Known limitations of this evaluation

- 100 lineages and 600 references is small next to DISC21 (1M references). The pair-level rates are the quantities that scale, but rates below 10⁻⁶ are not resolvable with this data.
- All roots come from one generator family (Stable Diffusion 1.x, via DiffusionDB) and edits from one model (SD-Turbo). Other generators and real photographs may behave differently.
- Social-media pipelines are simulated, not real uploads to platforms.
- The adversarial attack is a simplified white-box attack on PDQ alone. An attacker optimising against SSCD and the watermark simultaneously was not evaluated.
- The SSCD model was trained on DISC21 training images, a different distribution from AI art; no fine-tuning was done.
