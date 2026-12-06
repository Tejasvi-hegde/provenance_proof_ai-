"""Benchmark: how well does the system recover provenance after transformations?

    python evaluate.py
Writes results/results.md, results/results.json and results/*.png
"""
import json
import shutil
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from provenance import attacks, synth
from provenance.crypto import Identity
from provenance.fingerprint import hamming, phash
from provenance.registry import Registry, MATCH_THRESHOLD

OUT = Path(__file__).parent / "results"
N_LINEAGES = 30


def main():
    OUT.mkdir(exist_ok=True)
    tmp = Path(tempfile.mkdtemp())
    reg = Registry(tmp / "reg")
    ident = Identity("eval", tmp / "keys")

    nodes = {}   # node_id -> image
    leaves = []  # (leaf_id, leaf_img)
    for i in range(N_LINEAGES):
        img = synth.base_image(i)
        r = reg.register(img, ident, "gen")
        c_img = synth.derive(img, 1000 + i)
        c = reg.register(c_img, ident, "edit", r)
        g_img = synth.derive(c_img, 2000 + i)
        g = reg.register(g_img, ident, "edit", c)
        nodes.update({r: img, c: c_img, g: g_img})
        leaves.append((g, g_img))
    n = len(nodes)

    # 1) Robustness: attacked copy -> identify the exact registered node
    rob = {}
    for name, fn in attacks.ATTACKS.items():
        hits = sum(reg.nearest(fn(img), 1)[0][1] == nid for nid, img in nodes.items())
        rob[name] = 100 * hits / n

    # 2) Unregistered AI-edit of a registered leaf -> recover its parent
    ok = 0
    for i, (lid, limg) in enumerate(leaves):
        new = synth.derive(limg, 5000 + i)
        ok += reg.nearest(new, 1)[0][1] == lid
    parent_acc = 100 * ok / len(leaves)

    # 3) Threshold sweep: true derivatives vs unrelated images
    same = []
    for name, fn in attacks.ATTACKS.items():
        for nid, img in nodes.items():
            same.append(hamming(phash(fn(img)), reg.nodes[nid]["manifest"]["phash"]))
    unrel = []
    for s in range(10_000, 10_000 + 200):
        h = phash(synth.base_image(s))
        unrel.append(min(hamming(h, v["manifest"]["phash"]) for v in reg.nodes.values()))
    sweep = []
    for t in range(40, 131, 10):
        tpr = 100 * sum(d <= t for d in same) / len(same)
        fpr = 100 * sum(d <= t for d in unrel) / len(unrel)
        sweep.append((t, tpr, fpr))
    at = [x for x in sweep if x[0] == MATCH_THRESHOLD] or [min(sweep, key=lambda x: abs(x[0] - MATCH_THRESHOLD))]
    tpr_at, fpr_at = at[0][1], at[0][2]

    # 4) Tamper detection
    leaf = leaves[0][0]
    good, _ = reg.verify_chain(leaf)
    parent_id = reg.nodes[leaf]["manifest"]["parent"]
    reg.nodes[parent_id]["manifest"]["creator"] = "Mallory"   # forge attribution
    bad, rep = reg.verify_chain(leaf)

    # ---- outputs
    res = {"nodes": n, "robustness_top1_pct": rob, "parent_recovery_pct": parent_acc,
           "threshold": MATCH_THRESHOLD, "tpr_at_threshold": tpr_at,
           "fpr_at_threshold": fpr_at, "sweep": sweep,
           "tamper_detected": (good and not bad)}
    (OUT / "results.json").write_text(json.dumps(res, indent=1))

    md = [f"# Evaluation ({n} registered nodes, {N_LINEAGES} lineages x 3 generations)\n",
          "| Transformation | Correct node retrieved (top-1) |", "|---|---|"]
    md += [f"| {k} | {v:.1f}% |" for k, v in rob.items()]
    md += ["", f"- Unregistered AI-edit -> correct parent recovered: **{parent_acc:.1f}%**",
           f"- Match threshold {MATCH_THRESHOLD}/256 bits: true-match rate **{tpr_at:.1f}%**, "
           f"false-match rate on unrelated images **{fpr_at:.1f}%**",
           f"- Forged-attribution tamper detected: **{good and not bad}**"]
    (OUT / "results.md").write_text("\n".join(md))
    print("\n".join(md))

    fig, ax = plt.subplots(figsize=(8, 4))
    ks = list(rob)
    ax.barh(ks[::-1], [rob[k] for k in ks][::-1], color="#2a6f97")
    ax.set_xlim(0, 100)
    ax.set_xlabel("Correct registered node retrieved, top-1 (%)")
    ax.set_title("Provenance recovery after metadata-stripping transformations")
    for i, k in enumerate(ks[::-1]):
        ax.text(rob[k] + 1, i, f"{rob[k]:.0f}%", va="center")
    fig.tight_layout()
    fig.savefig(OUT / "robustness.png", dpi=150)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([s[0] for s in sweep], [s[1] for s in sweep], "o-", label="True matches found")
    ax.plot([s[0] for s in sweep], [s[2] for s in sweep], "s-", label="False matches (unrelated)")
    ax.axvline(MATCH_THRESHOLD, ls="--", c="gray")
    ax.set_xlabel("Hamming distance threshold (of 256 bits)")
    ax.set_ylabel("%")
    ax.legend()
    ax.set_title("Threshold selection")
    fig.tight_layout()
    fig.savefig(OUT / "threshold.png", dpi=150)
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
