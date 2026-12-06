# Evaluation (90 registered nodes, 30 lineages x 3 generations)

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

- Unregistered AI-edit -> correct parent recovered: **96.7%**
- Match threshold 90/256 bits: true-match rate **88.6%**, false-match rate on unrelated images **0.0%**
- Forged-attribution tamper detected: **True**