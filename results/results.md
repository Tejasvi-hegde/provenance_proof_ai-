# Evaluation results

**Not generated yet.** To produce them (CPU only, roughly an hour; `--threads` keeps the machine cool):

```
python scripts/download_models.py --data          # SSCD model + DiffusionDB images
python scripts/make_real_derivatives.py --n 100   # real SD-Turbo lineages (~1-2 h on CPU)
python evaluate.py --threads 4 --lineages 40 --no-scalability
```

This writes `results.md`, `results.json`, `calibration.json` and plots into this folder.
The methodology is described in [docs/EVALUATION.md](../docs/EVALUATION.md).
