"""Benchmark: can provenance be recovered after metadata is stripped and the image
is transformed, and how often does the system wrongly claim provenance?

    python evaluate.py                      # real data (default)
    python evaluate.py --dataset synthetic  # no downloads needed
    python evaluate.py --quick              # small, for a smoke test

Methodology (see docs/EVALUATION.md):
- Real data: Stable Diffusion images from DiffusionDB (CC0) as roots, each edited
  twice with SD-Turbo img2img (child, grandchild) + one unregistered extra edit
  (scripts/make_real_derivatives.py). Synthetic data is reported separately.
- The reference set = every lineage node + extra unrelated registered images.
  Unregistered distractor images are used as negative queries.
- Lineages are split 40/60 into VALIDATION (thresholds are chosen here, target
  pair-level false-match rate 1e-5) and TEST (all reported numbers).
- Every node is queried under 41 transformations at graded strengths.
- Methods: aHash/dHash/pHash (64 bit), a 256-bit DCT hash, PDQ, PDQ + dihedral,
  SSCD, and the full system (PDQ-dihedral OR SSCD, ORB keypoint re-ranking).
- 95% confidence intervals: cluster bootstrap over lineages (queries of the same
  lineage are not independent); Wilson intervals for false-match rates.
Outputs: results/results.md, results/results.json, results/calibration.json, plots.
"""
import argparse
import json
import math
import random
import sys
import tempfile
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from provenance import attacks, config, descriptors, localmatch, synth, watermark
from provenance.adversarial import evade_pdq, psnr
from provenance.fingerprint import BASELINE_HASHES, hex_to_bytes, pdq_dihedral, _POP
from provenance.index import BinaryIndex, VectorIndex

ROOT = Path(__file__).parent
OUT = ROOT / "results"
CACHE = ROOT / "external" / "cache"
REAL_DIR = ROOT / "external" / "real_lineages"
DDB_DIR = ROOT / "external" / "diffusiondb" / "part1"
TARGET_PAIR_FPR = 1e-5
MAX_LINEAGES = None
GENS = ["root", "child", "grand"]
METHODS = ["aHash-64", "dHash-64", "pHash-64", "DCT-256", "PDQ", "PDQ+dihedral", "SSCD", "Full system"]


def log(*a):
    print(*a, flush=True)


# =============================================================== statistics
def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 3
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def cluster_bootstrap(values, clusters, B=1000, seed=0):
    """Mean of `values` with a 95% CI resampling whole lineages."""
    values, clusters = np.asarray(values, float), np.asarray(clusters)
    if len(values) == 0:
        return float("nan"), float("nan"), float("nan")
    uniq = np.unique(clusters)
    idx = {c: np.where(clusters == c)[0] for c in uniq}
    sums = np.array([values[idx[c]].sum() for c in uniq])
    cnts = np.array([len(idx[c]) for c in uniq])
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(uniq), (B, len(uniq)))
    boots = sums[pick].sum(1) / cnts[pick].sum(1)
    return float(values.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def fmt_ci(t, pct=True):
    m, lo, hi = t
    if math.isnan(m):
        return "n/a"
    if pct:
        return f"{100*m:.1f}% [{100*lo:.1f}, {100*hi:.1f}]"
    return f"{m:.3g} [{lo:.3g}, {hi:.3g}]"


# ==================================================================== data
def load_real(max_lineages=None, n_extra_refs=300, n_distractors=400, seed=0):
    dirs = sorted(d for d in REAL_DIR.glob("*") if (d / "meta.json").exists())
    if max_lineages:
        dirs = dirs[:max_lineages]
    if not dirs:
        raise SystemExit(f"no real lineages in {REAL_DIR}: run scripts/make_real_derivatives.py")
    used = {json.loads((d / "meta.json").read_text(encoding="utf-8"))["source"] for d in dirs}
    pool = sorted(p for p in DDB_DIR.glob("*.png") if p.name not in used)
    random.Random(seed).shuffle(pool)
    lineages = [{"name": d.name, **{g: d / f"{g}.png" for g in GENS + ["extra"]},
                 "meta": json.loads((d / "meta.json").read_text(encoding="utf-8"))} for d in dirs]
    extra_refs = pool[:n_extra_refs]
    distractors = pool[n_extra_refs:n_extra_refs + n_distractors]
    loader = lambda p: Image.open(p).convert("RGB")
    return lineages, extra_refs, distractors, loader


def load_synthetic(n_lineages=100, n_extra_refs=300, n_distractors=400):
    lineages = []
    for i in range(n_lineages):
        r = synth.base_image(i)
        c = synth.derive(r, 1000 + i)
        g = synth.derive(c, 2000 + i)
        e = synth.derive(g, 5000 + i)
        lineages.append({"name": f"syn{i}", "root": r, "child": c, "grand": g, "extra": e, "meta": {}})
    extra_refs = [synth.base_image(20_000 + i) for i in range(n_extra_refs)]
    distractors = [synth.base_image(10_000 + i) for i in range(n_distractors)]
    return lineages, extra_refs, distractors, (lambda x: x if isinstance(x, Image.Image) else Image.open(x).convert("RGB"))


# ================================================================ features
class FeatureSet:
    """Fingerprints of a list of images, every method at once."""

    def __init__(self, use_sscd):
        self.use_sscd = use_sscd
        self.h = {k: [] for k in BASELINE_HASHES}   # packed bytes
        self.dih = []                                # (8, 32) PDQ dihedral
        self.sscd = []
        self.orb = []
        self.keep_orb = False

    def add(self, img):
        for k, fn in BASELINE_HASHES.items():
            if k == "PDQ":
                continue
            self.h[k].append(hex_to_bytes(fn(img)))
        variants, _ = pdq_dihedral(img)
        v = np.stack([hex_to_bytes(x) for x in variants])
        self.dih.append(v)
        self.h["PDQ"].append(v[0])
        if self.keep_orb:
            self.orb.append(localmatch.features(img))

    def finish(self, imgs_for_sscd=None):
        self.h = {k: np.stack(v) for k, v in self.h.items()}
        self.dih = np.stack(self.dih)
        return self


def sscd_embed(imgs, label):
    out = []
    t0 = time.time()
    for i in range(0, len(imgs), 32):
        out.append(descriptors.embed(imgs[i:i + 32]))
        if i % 640 == 0:
            log(f"    SSCD {label}: {i}/{len(imgs)} ({time.time()-t0:.0f}s)")
    return np.concatenate(out) if out else np.zeros((0, 512), np.float32)


def hamming_matrix(Q, R):
    """(nq, B) x (nr, B) packed -> (nq, nr) Hamming distances, chunked."""
    out = np.empty((len(Q), len(R)), dtype=np.int16)
    for i in range(0, len(Q), 256):
        x = np.bitwise_xor(Q[i:i + 256, None, :], R[None, :, :])
        out[i:i + 256] = _POP[x].sum(-1)
    return out


# ================================================================ benchmark
def run(dataset: str, quick: bool, do_wm: bool, do_adv: bool, seed=0):
    t_start = time.time()
    use_sscd = descriptors.available()
    log(f"\n=== dataset: {dataset}  (SSCD: {use_sscd}, watermark: {do_wm and watermark.available()})")
    if dataset == "real":
        lineages, extra_refs, distractors, load = load_real(
            max_lineages=12 if quick else MAX_LINEAGES, n_extra_refs=60 if quick else 300,
            n_distractors=60 if quick else 400)
    else:
        lineages, extra_refs, distractors, load = load_synthetic(
            n_lineages=12 if quick else 100, n_extra_refs=60 if quick else 300,
            n_distractors=60 if quick else 400)
    rng = random.Random(seed)
    order = list(range(len(lineages)))
    rng.shuffle(order)
    n_val = max(2, int(0.4 * len(order)))
    split = {i: ("val" if k < n_val else "test") for k, i in enumerate(order)}

    # ----------------------------------------------------------- references
    refs = []  # dicts: lineage (int, -1-k for extra), gen, img
    for li, L in enumerate(lineages):
        for g in GENS:
            refs.append({"lineage": li, "gen": g, "img": load(L[g])})
    for k, p in enumerate(extra_refs):
        refs.append({"lineage": -1 - k, "gen": "root", "img": load(p)})
    ref_lineage = np.array([r["lineage"] for r in refs])
    log(f"  references: {len(refs)} ({len(lineages)} lineages x 3 + {len(extra_refs)} unrelated)")
    RF = FeatureSet(use_sscd)
    RF.keep_orb = True
    for r in refs:
        RF.add(r["img"])
    RF.finish()
    R_sscd = sscd_embed([r["img"] for r in refs], "refs") if use_sscd else None

    # -------------------------------------------------------------- queries
    suite = list(attacks.SUITE_FLAT.items())
    if quick:
        suite = [s for s in suite if s[0] in {"none", "JPEG q30", "crop 70% (random)", "rotate 90°",
                                               "mirror", "meme caption", "multi-hop repost", "blur r2"}]
    qmeta = []   # gt ref index (or -1), lineage, attack, family, split, kind
    QF = FeatureSet(use_sscd)
    q_imgs_sscd = []
    t0 = time.time()
    for ri, r in enumerate(refs):
        if r["lineage"] < 0:
            continue
        for label, (fam, fn) in suite:
            q = fn(r["img"], ri)
            QF.add(q)
            q_imgs_sscd.append(q)
            qmeta.append({"gt": ri, "lineage": r["lineage"], "gen": r["gen"], "attack": label,
                          "family": fam, "split": split[r["lineage"]], "kind": "copy"})
        if ri % 30 == 0:
            log(f"    queries: ref {ri}/{len(lineages)*3} ({time.time()-t0:.0f}s)")
    # unregistered extra edits (parent recovery) - clean and after a social-media hop
    for li, L in enumerate(lineages):
        e = load(L["extra"])
        for label, fn in [("none", lambda i: i), ("social-media upload", attacks.social_media)]:
            q = fn(e)
            QF.add(q)
            q_imgs_sscd.append(q)
            qmeta.append({"gt": li * 3 + 2, "lineage": li, "gen": "extra", "attack": label,
                          "family": "edit", "split": split[li], "kind": "extra"})
    # negatives: unregistered distractors under a few attacks
    neg_attacks = ["none", "JPEG q50", "crop 70% (random)", "screenshot", "meme caption", "mirror"]
    for k, p in enumerate(distractors):
        img = load(p)
        for label in neg_attacks:
            q = attacks.SUITE_FLAT[label][1](img, k)
            QF.add(q)
            q_imgs_sscd.append(q)
            qmeta.append({"gt": -1, "lineage": -10_000 - k, "gen": "-", "attack": label,
                          "family": "distractor", "split": "val" if k % 5 < 2 else "test",
                          "kind": "negative"})
    QF.finish()
    Q_sscd = sscd_embed(q_imgs_sscd, "queries") if use_sscd else None
    nq = len(qmeta)
    log(f"  queries: {nq}  (features {time.time()-t0:.0f}s)")
    q_split = np.array([m["split"] for m in qmeta])
    q_kind = np.array([m["kind"] for m in qmeta])
    q_gt = np.array([m["gt"] for m in qmeta])
    q_lin = np.array([m["lineage"] for m in qmeta])

    # --------------------------------------------------------- score matrices
    # higher = more similar for every method
    S = {}
    for k in ["aHash-64", "dHash-64", "pHash-64", "DCT-256", "PDQ"]:
        S[k] = -hamming_matrix(QF.h[k], RF.h[k]).astype(np.float32)
    dih = np.min(np.stack([hamming_matrix(QF.dih[:, v, :], RF.h["PDQ"]) for v in range(8)]), axis=0)
    S["PDQ+dihedral"] = -dih.astype(np.float32)
    if use_sscd:
        S["SSCD"] = (Q_sscd @ R_sscd.T).astype(np.float32)
    methods = [m for m in METHODS if m in S or m == "Full system"]

    # negatives for calibration: pairs from DIFFERENT lineages
    same_lin = (q_lin[:, None] == ref_lineage[None, :])
    val_rows = q_split == "val"

    def threshold_at(Sm, rows, fpr):
        neg = Sm[rows][~same_lin[rows]]
        k = max(1, int(fpr * neg.size))
        return float(np.partition(neg.ravel(), -k)[-k]) + 1e-6   # strictly above k-th largest

    thr = {m: threshold_at(S[m], val_rows, TARGET_PAIR_FPR) for m in S}
    log("  thresholds (val, pair FPR 1e-5): " + ", ".join(f"{m}={v:.3f}" for m, v in thr.items()))

    # ---------------------------------------------------- full system (vectorised replica)
    pdq_T = -thr["PDQ+dihedral"]            # distance threshold
    sscd_T = thr.get("SSCD")
    def sys_score(d, s):
        s_pdq = np.maximum(0, 1 - d / 128.0)
        return s_pdq if s is None else 0.75 * s + 0.25 * s_pdq
    fused = sys_score(dih.astype(np.float32), S.get("SSCD"))
    glob_match = dih <= pdq_T
    if use_sscd:
        glob_match |= S["SSCD"] >= sscd_T
    # ORB keypoint second stage on top-k candidates of queries with no global match
    K = config.TOPK
    topk = np.argsort(-fused, axis=1)[:, :K]
    if use_sscd:
        topk = np.concatenate([topk, np.argsort(-S["SSCD"], axis=1)[:, :K]], 1)
    topk = np.concatenate([topk, np.argsort(dih, axis=1)[:, :K]], 1)
    inl = {}
    need = np.where(~glob_match.any(1))[0]
    log(f"  ORB re-ranking for {len(need)} queries without a global match ...")
    t0 = time.time()
    q_img_lookup = q_imgs_sscd
    for qi in need:
        qf = localmatch.features(q_img_lookup[qi])
        for ri in dict.fromkeys(topk[qi]):
            inl[(qi, ri)] = localmatch.inliers(None, None, q_feat=qf, r_feat=RF.orb[ri])
    log(f"    done ({time.time()-t0:.0f}s)")
    # calibrate MIN_INLIERS on val: largest inlier count among wrong-lineage candidates
    neg_inl = sorted(v for (qi, ri), v in inl.items()
                     if q_split[qi] == "val" and q_lin[qi] != ref_lineage[ri])
    min_inl = max(localmatch.MIN_INLIERS, (neg_inl[-max(1, len(neg_inl) // 1000)] + 1) if neg_inl else 0)
    # final decision + top-1 for the full system
    sys_top, sys_match, sys_score_top = np.zeros(nq, int), np.zeros(nq, bool), np.zeros(nq)
    for qi in range(nq):
        row = fused[qi]
        if glob_match[qi].any():
            cand = np.where(glob_match[qi])[0]
            best = cand[np.argmax(row[cand])]
            sys_top[qi], sys_match[qi], sys_score_top[qi] = best, True, row[best]
        else:
            kp = [(inl.get((qi, ri), 0), ri) for ri in dict.fromkeys(topk[qi])]
            kp = [x for x in kp if x[0] >= min_inl]
            if kp:
                v, best = max(kp)
                sys_top[qi], sys_match[qi], sys_score_top[qi] = best, True, 0.5 + min(v, 200) / 400
            else:
                best = int(np.argmax(row))
                sys_top[qi], sys_match[qi], sys_score_top[qi] = best, False, row[best]

    # ------------------------------------------------------------ per-method top-1
    top1, match1, score1 = {}, {}, {}
    for m in S:
        top1[m] = np.argmax(S[m], axis=1)
        score1[m] = S[m][np.arange(nq), top1[m]]
        match1[m] = score1[m] >= thr[m]
    top1["Full system"], match1["Full system"], score1["Full system"] = sys_top, sys_match, sys_score_top

    res = {"dataset": dataset, "n_lineages": len(lineages), "n_refs": len(refs),
           "n_queries": nq, "n_val_lineages": n_val, "n_test_lineages": len(lineages) - n_val,
           "target_pair_fpr": TARGET_PAIR_FPR, "sscd": use_sscd, "thresholds": {}}
    res["thresholds"] = {m: thr[m] for m in thr}
    res["thresholds"]["ORB min inliers"] = min_inl
    test_copy = (q_split == "test") & (q_kind == "copy")
    test_neg = (q_split == "test") & (q_kind == "negative")
    test_extra = (q_split == "test") & (q_kind == "extra")

    # ---- robustness per attack (test): correct node AND accepted by the threshold
    attacks_order = [lab for lab, _ in suite]
    rob = {m: {} for m in methods}
    rob_top1 = {m: {} for m in methods}
    rob_lineage = {m: {} for m in methods}
    for m in methods:
        correct_node = (top1[m] == q_gt) & match1[m]
        correct_lin = (ref_lineage[top1[m]] == q_lin) & match1[m]
        for a in attacks_order:
            rows = test_copy & (np.array([x["attack"] for x in qmeta]) == a)
            rob[m][a] = cluster_bootstrap(correct_node[rows], q_lin[rows])
            rob_lineage[m][a] = cluster_bootstrap(correct_lin[rows], q_lin[rows])
            rob_top1[m][a] = float((top1[m][rows] == q_gt[rows]).mean())
    res["robustness_node"] = {m: {a: rob[m][a] for a in attacks_order} for m in methods}
    res["robustness_lineage"] = {m: {a: rob_lineage[m][a] for a in attacks_order} for m in methods}
    res["top1_no_threshold"] = rob_top1

    # ---- overall + family summaries
    fam = np.array([x["family"] for x in qmeta])
    families = list(dict.fromkeys(x["family"] for x in qmeta if x["kind"] == "copy"))
    summary = {}
    for m in methods:
        cn = (top1[m] == q_gt) & match1[m]
        cl = (ref_lineage[top1[m]] == q_lin) & match1[m]
        fp = match1[m] & test_neg
        summary[m] = {
            "node_acc": cluster_bootstrap(cn[test_copy], q_lin[test_copy]),
            "lineage_acc": cluster_bootstrap(cl[test_copy], q_lin[test_copy]),
            "query_fpr": wilson(int(fp.sum()), int(test_neg.sum())),
            "families": {f: cluster_bootstrap(cl[test_copy & (fam == f)], q_lin[test_copy & (fam == f)])
                         for f in families},
            "parent_recovery_top1": cluster_bootstrap((top1[m] == q_gt)[test_extra], q_lin[test_extra]),
            "parent_recovery_lineage_top1": cluster_bootstrap(
                (ref_lineage[top1[m]] == q_lin)[test_extra], q_lin[test_extra]),
        }
        # pair-level FPR on test
        if m in S:
            rows = q_split == "test"
            neg = S[m][rows][~same_lin[rows]]
            summary[m]["pair_fpr"] = wilson(int((neg >= thr[m]).sum()), int(neg.size))
    res["summary"] = summary

    # ---- micro-AP (ISC-2021 style, one prediction per query, test split)
    def micro_ap(scores, correct, n_pos):
        o = np.argsort(-scores)
        c = correct[o]
        tp = np.cumsum(c)
        prec = tp / np.arange(1, len(c) + 1)
        return float((prec * c).sum() / max(1, n_pos))
    rows = test_copy | test_neg
    res["micro_ap"] = {m: micro_ap(score1[m][rows], (top1[m] == q_gt)[rows] & (q_gt[rows] >= 0),
                                   int(test_copy.sum())) for m in methods}

    # ---- ROC (pair-level, test) for plotting
    roc = {}
    for m in S:
        rows = q_split == "test"
        pos = S[m][rows & (q_kind == "copy")][np.arange((rows & (q_kind == "copy")).sum()),
                                              q_gt[rows & (q_kind == "copy")]]
        neg = S[m][rows][~same_lin[rows]]
        ts = np.unique(np.quantile(np.concatenate([pos, neg]), np.linspace(0, 1, 400)))
        negs = np.sort(neg)
        poss = np.sort(pos)
        fpr = 1 - np.searchsorted(negs, ts, side="left") / len(negs)
        tpr = 1 - np.searchsorted(poss, ts, side="left") / len(poss)
        roc[m] = (fpr.tolist(), tpr.tolist())
        res.setdefault("tpr_at_fpr", {})[m] = {
            str(f): float(np.interp(f, fpr[::-1], tpr[::-1])) for f in (1e-2, 1e-3, 1e-4, 1e-5)}

    # ---- generation confusion for the full system (test copies, correct lineage)
    conf = np.zeros((3, 3), int)
    m = "Full system"
    for qi in np.where(test_copy & match1[m] & (ref_lineage[top1[m]] == q_lin))[0]:
        conf[GENS.index(qmeta[qi]["gen"]), GENS.index(refs[top1[m][qi]]["gen"])] += 1
    res["generation_confusion"] = conf.tolist()

    # ---- parent claims: genuine (child->root, grand->child, extra->grand) vs fake
    pairs_true, pairs_fake = [], []
    rr = random.Random(seed + 1)
    extra_feats = {}
    for li, L in enumerate(lineages):
        base = li * 3
        for qidx, pidx in ((base + 1, base), (base + 2, base + 1)):
            pairs_true.append((li, ("ref", qidx), pidx))
            fake = rr.choice([j for j in range(len(refs)) if refs[j]["lineage"] != li])
            pairs_fake.append((li, ("ref", qidx), fake))
        eq = next(i for i, x in enumerate(qmeta) if x["kind"] == "extra" and x["lineage"] == li
                  and x["attack"] == "none")
        pairs_true.append((li, ("q", eq), base + 2))
        fake = rr.choice([j for j in range(len(refs)) if refs[j]["lineage"] != li])
        pairs_fake.append((li, ("q", eq), fake))

    def pair_scores(pairs):
        out = []
        for li, (src, i), p in pairs:
            if src == "ref":
                d = int(min(_POP[np.bitwise_xor(RF.dih[i][v], RF.h["PDQ"][p])].sum()
                            for v in range(8)))
                s = float(R_sscd[i] @ R_sscd[p]) if use_sscd else None
                orb_f = RF.orb[i]
            else:
                d = int(dih[i, p])
                s = float(Q_sscd[i] @ R_sscd[p]) if use_sscd else None
                orb_f = localmatch.features(q_img_lookup[i])
            out.append((li, d, s, orb_f, p))
        return out
    pt, pf = pair_scores(pairs_true), pair_scores(pairs_fake)
    val_l = {li for li, s in split.items() if s == "val"}
    # choose parent thresholds on val so that <= 1% of fake parent claims pass
    fake_val = [x for x in pf if x[0] in val_l]
    par_pdq = int(np.percentile([x[1] for x in fake_val], 1)) - 1 if fake_val else config.PARENT_PDQ
    par_sscd = float(np.percentile([x[2] for x in fake_val], 99)) + 1e-3 if (use_sscd and fake_val) else config.PARENT_SSCD

    def accept(x, pdq_t, sscd_t, inl_t):
        li, d, s, of, p = x
        if d <= pdq_t or (s is not None and s >= sscd_t):
            return True
        return localmatch.inliers(None, None, q_feat=of, r_feat=RF.orb[p]) >= inl_t
    par_inl = max(config.PARENT_INLIERS, min_inl // 2)
    test_true = [x for x in pt if x[0] not in val_l]
    test_fake = [x for x in pf if x[0] not in val_l]
    res["parent_claims"] = {
        "thresholds": {"PARENT_PDQ": par_pdq, "PARENT_SSCD": par_sscd, "PARENT_INLIERS": par_inl},
        "genuine_accepted": wilson(sum(accept(x, par_pdq, par_sscd, par_inl) for x in test_true), len(test_true)),
        "fake_accepted": wilson(sum(accept(x, par_pdq, par_sscd, par_inl) for x in test_fake), len(test_fake)),
    }

    # ---- laundering: register a copy / real edit as a NEW ROOT -> should be refused
    attacked_copies = test_copy
    res["laundering"] = {
        "copies_refused": cluster_bootstrap(sys_match[attacked_copies], q_lin[attacked_copies]),
        "real_edits_refused": wilson(int(sys_match[test_extra].sum()), int(test_extra.sum())),
        "real_edits_refused_parent_thr": None,
        "unrelated_wrongly_refused": wilson(int(sys_match[test_neg].sum()), int(test_neg.sum())),
    }
    # with the looser parent thresholds (stricter laundering policy)
    ex = np.where(test_extra)[0]
    loose = [(dih[qi].min() <= par_pdq) or (use_sscd and S["SSCD"][qi].max() >= par_sscd) for qi in ex]
    neg_rows = np.where(test_neg)[0]
    loose_neg = [(dih[qi].min() <= par_pdq) or (use_sscd and S["SSCD"][qi].max() >= par_sscd) for qi in neg_rows]
    res["laundering"]["real_edits_refused_parent_thr"] = wilson(int(sum(loose)), len(loose))
    res["laundering"]["unrelated_wrongly_refused_parent_thr"] = wilson(int(sum(loose_neg)), len(loose_neg))

    # ---- watermark (TrustMark) on a subset of test nodes
    if do_wm and watermark.available():
        res["watermark"] = eval_watermark(refs, [i for i in range(len(lineages) * 3)
                                                  if split[refs[i]["lineage"]] == "test"],
                                          quick, R_sscd, RF, pdq_T, sscd_T)
    # ---- adversarial evasion of PDQ
    if do_adv:
        res["adversarial"] = eval_adversarial(refs, [i for i in range(len(lineages) * 3)
                                                      if split[refs[i]["lineage"]] == "test"],
                                              quick, R_sscd, pdq_T, sscd_T, do_wm and watermark.available())

    # ---- end-to-end sanity: the real Registry.identify agrees with the replica
    if dataset == "real":
        res["end_to_end"] = end_to_end_check(refs, qmeta, q_img_lookup, sys_match, sys_top,
                                             pdq_T, sscd_T, min_inl, quick)

    res["calibration"] = {"PDQ_MATCH": int(math.floor(pdq_T)), "SSCD_MATCH": sscd_T,
                          "MIN_INLIERS": int(min_inl), **res["parent_claims"]["thresholds"]}
    res["runtime_s"] = time.time() - t_start
    res["_plots"] = {"roc": roc, "attacks": attacks_order, "families": families}
    return res


# ============================================================= sub-studies
def eval_watermark(refs, test_nodes, quick, R_sscd, RF, pdq_T, sscd_T):
    log("  watermark study (TrustMark) ...")
    rng = random.Random(7)
    nodes = rng.sample(test_nodes, min(len(test_nodes), 10 if quick else 60))
    labels = ["none", "JPEG q50", "JPEG q30", "resize 50%", "blur r2", "noise ±16", "crop 90% (random)",
              "crop 70% (random)", "crop 50% (random)", "rotate 5°", "rotate 15°", "mirror", "meme caption",
              "text overlay", "screenshot", "social-media upload", "multi-hop repost", "vintage filter"]
    out = {lab: [0, 0] for lab in labels}
    psnrs = []
    t0 = time.time()
    for k, ri in enumerate(nodes):
        wid = rng.getrandbits(watermark.BITS) or 1
        wimg = watermark.embed(refs[ri]["img"], wid)
        psnrs.append(psnr(refs[ri]["img"], wimg))
        for lab in labels:
            q = attacks.SUITE_FLAT[lab][1](wimg, ri)
            out[lab][0] += watermark.detect(q) == wid
            out[lab][1] += 1
        if k % 10 == 0:
            log(f"    {k}/{len(nodes)} ({time.time()-t0:.0f}s)")
    # spoofing: copy a registered watermark id onto unrelated images -> must not confirm
    spoof_conf = 0
    n_spoof = 5 if quick else 20
    for k in range(n_spoof):
        victim = rng.choice(nodes)
        other = refs[rng.choice([i for i in range(len(refs)) if refs[i]["lineage"] != refs[victim]["lineage"]])]["img"]
        sp = watermark.embed(other, 12345)
        decoded = watermark.detect(sp) == 12345
        d = int(min(_POP[np.bitwise_xor(hex_to_bytes(h), RF.h["PDQ"][victim])].sum()
                    for h in pdq_dihedral(sp)[0]))
        s = float(descriptors.embed_one(sp) @ R_sscd[victim]) if R_sscd is not None else None
        conf = d <= config.WM_CONFIRM_PDQ or (s is not None and s >= config.WM_CONFIRM_SSCD)
        spoof_conf += decoded and conf
    return {"n_nodes": len(nodes), "psnr_mean": float(np.mean(psnrs)),
            "decode_rate": {lab: wilson(a, b) for lab, (a, b) in out.items()},
            "spoof_accepted": wilson(spoof_conf, n_spoof)}


def eval_adversarial(refs, test_nodes, quick, R_sscd, pdq_T, sscd_T, wm):
    log("  adversarial PDQ-evasion study ...")
    rng = random.Random(11)
    nodes = rng.sample(test_nodes, min(len(test_nodes), 8 if quick else 50))
    rows = []
    for ri in nodes:
        img = refs[ri]["img"]
        if wm:
            img = watermark.embed(img, 4242)
        r = evade_pdq(img, target_distance=int(pdq_T) + 1, min_psnr=32.0)
        row = {"evaded_pdq": r["success"], "psnr": r["psnr"], "distance": r["distance"]}
        if R_sscd is not None:
            row["sscd_sim"] = float(descriptors.embed_one(r["image"]) @ R_sscd[ri])
            row["sscd_still_matches"] = row["sscd_sim"] >= sscd_T
        if wm:
            row["watermark_survives"] = watermark.detect(r["image"]) == 4242
        rows.append(row)
    n = len(rows)
    ev = [x for x in rows if x["evaded_pdq"]]
    out = {"n": n, "pdq_evaded": wilson(len(ev), n),
           "mean_psnr_of_evasions": float(np.mean([x["psnr"] for x in ev])) if ev else None}
    if R_sscd is not None:
        out["sscd_still_detects_evaded"] = wilson(sum(x["sscd_still_matches"] for x in ev), len(ev))
    if wm:
        out["watermark_survives_evaded"] = wilson(sum(x["watermark_survives"] for x in ev), len(ev))
    return out


def end_to_end_check(refs, qmeta, q_imgs, sys_match, sys_top, pdq_T, sscd_T, min_inl, quick):
    """Register the references in a real Registry with the calibrated thresholds
    and compare Registry.identify() with the benchmark's vectorised replica."""
    from provenance.crypto import Identity
    from provenance.registry import Registry
    log("  end-to-end Registry.identify() check ...")
    saved = (config.PDQ_MATCH, config.SSCD_MATCH, config.MIN_INLIERS, config.TOPK)
    config.PDQ_MATCH, config.SSCD_MATCH, config.MIN_INLIERS = int(math.floor(pdq_T)), sscd_T, min_inl
    tmp = Path(tempfile.mkdtemp())
    try:
        ca, lo = Identity.ephemeral("Registry Authority"), Identity.ephemeral("Log")
        reg = Registry.create(tmp, ca, lo, use_watermark=False)
        bot = Identity.ephemeral("Bench")
        reg.enroll("Bench", bot.public_hex)
        node_of = {}
        for i, r in enumerate(refs):
            node_of[i] = reg.register(r["img"], bot, "bench", None, f"ref {i}", enforce_policy=False)
        inv = {v: k for k, v in node_of.items()}
        rng = random.Random(3)
        sample = rng.sample(range(len(qmeta)), min(len(qmeta), 40 if quick else 300))
        agree = 0
        for qi in sample:
            res = reg.identify(q_imgs[qi], use_watermark=False)
            m = res["status"] in ("exact", "derived")
            same = (m == bool(sys_match[qi])) and (not m or refs[inv[res["node"]]]["lineage"] == refs[sys_top[qi]]["lineage"])
            agree += same
        return {"sampled": len(sample), "agreement": agree / len(sample)}
    finally:
        config.PDQ_MATCH, config.SSCD_MATCH, config.MIN_INLIERS, config.TOPK = saved


def scalability(quick):
    log("\n=== scalability")
    rng = np.random.default_rng(0)
    sizes = [1_000, 10_000, 100_000] + ([] if quick else [1_000_000])
    out = {"binary_numpy_ms": {}, "binary_faiss_ms": {}, "sscd_flat_ms": {}}
    for n in sizes:
        codes = rng.integers(0, 256, (n, 32), dtype=np.uint8)
        q = [bytes(rng.integers(0, 256, 32, dtype=np.uint8)).hex() for _ in range(8)]
        for key, uf in (("binary_numpy_ms", False), ("binary_faiss_ms", True)):
            ix = BinaryIndex(use_faiss=uf)
            ix.add_many([str(i) for i in range(n)], codes)
            t = time.perf_counter()
            for _ in range(5):
                ix.search(q, 5)
            out[key][n] = (time.perf_counter() - t) / 5 * 1000
        if n <= 100_000 or not quick:
            vecs = rng.standard_normal((min(n, 500_000), 512)).astype(np.float32)
            vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
            vx = VectorIndex(use_faiss=True)
            vx.add_many([str(i) for i in range(len(vecs))], vecs)
            t = time.perf_counter()
            for _ in range(5):
                vx.search(vecs[0], 5)
            out["sscd_flat_ms"][len(vecs)] = (time.perf_counter() - t) / 5 * 1000
        log(f"  N={n:>9,}: numpy {out['binary_numpy_ms'][n]:.1f} ms, faiss {out['binary_faiss_ms'][n]:.1f} ms")
    # per-image costs
    img = synth.base_image(1).resize((512, 512))
    def timeit(fn, k=5):
        fn()
        t = time.perf_counter()
        for _ in range(k):
            fn()
        return (time.perf_counter() - t) / k * 1000
    per = {"PDQ + 8 dihedral (ms)": timeit(lambda: pdq_dihedral(img)),
           "ORB features (ms)": timeit(lambda: localmatch.features(img))}
    if descriptors.available():
        per["SSCD embedding, CPU (ms)"] = timeit(lambda: descriptors.embed_one(img))
    if watermark.available():
        per["TrustMark decode, CPU (ms)"] = timeit(lambda: watermark.detect(img), 3)
    out["per_image"] = per
    out["memory_bytes_per_asset"] = {"PDQ": 32, "SSCD (float32)": 2048}
    return out


# ================================================================ reporting
def plots(res_by_ds, scal):
    OUT.mkdir(exist_ok=True)
    for ds, res in res_by_ds.items():
        fams = res["_plots"]["families"]
        ms = [m for m in METHODS if m in res["summary"]]
        fig, ax = plt.subplots(figsize=(12, 5))
        w = 0.8 / len(ms)
        x = np.arange(len(fams))
        cmap = plt.get_cmap("tab10")
        for i, m in enumerate(ms):
            vals = [100 * res["summary"][m]["families"][f][0] for f in fams]
            ax.bar(x + i * w, vals, w, label=m, color=cmap(i))
        ax.set_xticks(x + w * (len(ms) - 1) / 2)
        ax.set_xticklabels(fams, rotation=30, ha="right")
        ax.set_ylabel("Correct lineage recovered & accepted (%)")
        ax.set_ylim(0, 100)
        ax.set_title(f"Robustness by transformation family ({ds} data, test split)")
        ax.legend(ncol=4, fontsize=8, loc="lower left")
        fig.tight_layout()
        fig.savefig(OUT / f"robustness_{ds}.png", dpi=150)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(6, 5))
        for i, (m, (fpr, tpr)) in enumerate(res["_plots"]["roc"].items()):
            ax.plot(np.maximum(fpr, 1e-7), tpr, label=m, color=cmap(i))
        ax.set_xscale("log")
        ax.set_xlim(1e-6, 1)
        ax.axvline(TARGET_PAIR_FPR, ls="--", c="gray")
        ax.set_xlabel("False-match rate (pairs from different lineages)")
        ax.set_ylabel("True-match rate (attacked copy vs its source)")
        ax.set_title(f"ROC ({ds} data, test split)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(OUT / f"roc_{ds}.png", dpi=150)
        plt.close(fig)

        # per-attack heat map
        atk = res["_plots"]["attacks"]
        M = np.array([[100 * res["robustness_lineage"][m][a][0] for a in atk] for m in ms])
        fig, ax = plt.subplots(figsize=(16, 4.2))
        im = ax.imshow(M, aspect="auto", cmap="RdYlGn", vmin=0, vmax=100)
        ax.set_yticks(range(len(ms)))
        ax.set_yticklabels(ms)
        ax.set_xticks(range(len(atk)))
        ax.set_xticklabels(atk, rotation=70, ha="right", fontsize=7)
        for i in range(len(ms)):
            for j in range(len(atk)):
                ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=6)
        fig.colorbar(im, ax=ax, label="% correct lineage")
        ax.set_title(f"Per-attack recovery ({ds} data, test split)")
        fig.tight_layout()
        fig.savefig(OUT / f"attacks_{ds}.png", dpi=150)
        plt.close(fig)

    if scal:
        fig, ax = plt.subplots(figsize=(6, 4))
        for key, lab in (("binary_numpy_ms", "PDQ, numpy popcount"), ("binary_faiss_ms", "PDQ, FAISS binary"),
                         ("sscd_flat_ms", "SSCD 512-d, FAISS flat")):
            d = scal[key]
            ks = sorted(int(k) for k in d)
            ax.plot(ks, [d[k] if k in d else d[str(k)] for k in ks], "o-", label=lab)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Registered assets")
        ax.set_ylabel("Query latency (ms, exact search)")
        ax.legend()
        ax.set_title("Search scalability (CPU)")
        fig.tight_layout()
        fig.savefig(OUT / "scalability.png", dpi=150)
        plt.close(fig)


def markdown(res_by_ds, scal):
    L = ["# Evaluation results", "",
         "Generated by `python evaluate.py`. Methodology: [docs/EVALUATION.md](../docs/EVALUATION.md). "
         "All accuracy numbers are on the **test split** with thresholds chosen on the separate "
         "**validation split**; brackets are 95% confidence intervals (cluster bootstrap over lineages, "
         "Wilson intervals for false-match rates).", ""]
    for ds, r in res_by_ds.items():
        L += [f"## Dataset: {ds}", "",
              f"{r['n_lineages']} lineages (root -> child -> grandchild; {r['n_val_lineages']} validation / "
              f"{r['n_test_lineages']} test), {r['n_refs']} registered references, {r['n_queries']:,} queries. "
              f"Thresholds target a pair-level false-match rate of {r['target_pair_fpr']:.0e}.", "",
              "### Summary", "",
              "| Method | Correct node | Correct lineage | Unrelated image falsely matched (query FPR) | Pair FPR | µAP |",
              "|---|---|---|---|---|---|"]
        for m, s in r["summary"].items():
            pf = fmt_ci(s["pair_fpr"], pct=False) if "pair_fpr" in s else "-"
            L.append(f"| {m} | {fmt_ci(s['node_acc'])} | {fmt_ci(s['lineage_acc'])} | "
                     f"{fmt_ci(s['query_fpr'])} | {pf} | {r['micro_ap'][m]:.3f} |")
        fams = r["_plots"]["families"]
        L += ["", "### Correct lineage recovered, by transformation family", "",
              "| Family | " + " | ".join(r["summary"]) + " |", "|---" * (len(r["summary"]) + 1) + "|"]
        for f in fams:
            L.append(f"| {f} | " + " | ".join(f"{100*r['summary'][m]['families'][f][0]:.1f}%"
                                               for m in r["summary"]) + " |")
        L += ["", f"Per-attack detail (41 transformations): `results/attacks_{ds}.png`, "
              "`results/results.json`.", "", "### True-match rate at fixed false-match rates (pair level)", "",
              "| Method | @1e-2 | @1e-3 | @1e-4 | @1e-5 |", "|---|---|---|---|---|"]
        for m, d in r.get("tpr_at_fpr", {}).items():
            L.append(f"| {m} | " + " | ".join(f"{100*d[k]:.1f}%" for k in ("0.01", "0.001", "0.0001", "1e-05")) + " |")
        s = r["summary"]["Full system"]
        L += ["", "### Lineage questions (full system)", "",
              f"- Unregistered new AI edit of a registered grandchild: correct **parent** is the top-1 result "
              f"{fmt_ci(s['parent_recovery_top1'])}, correct **lineage** {fmt_ci(s['parent_recovery_lineage_top1'])}.",
              f"- Generation confusion (rows = true generation of the query, cols = predicted; root/child/grand): "
              f"`{r['generation_confusion']}`"]
        pc = r["parent_claims"]
        L += [f"- Parent-claim check: genuine parent claims accepted {fmt_ci(pc['genuine_accepted'])}; "
              f"fake parent claims accepted {fmt_ci(pc['fake_accepted'])}."]
        la = r["laundering"]
        L += [f"- Laundering (registering someone else's image as a new root): attacked copies refused "
              f"{fmt_ci(la['copies_refused'])}; real AI edits refused {fmt_ci(la['real_edits_refused'])} "
              f"(strict) / {fmt_ci(la['real_edits_refused_parent_thr'])} (loose policy); "
              f"genuinely new images wrongly refused {fmt_ci(la['unrelated_wrongly_refused'])} (strict) / "
              f"{fmt_ci(la['unrelated_wrongly_refused_parent_thr'])} (loose)."]
        if "watermark" in r:
            w = r["watermark"]
            L += ["", "### Watermark (TrustMark Q, 40-bit id, BCH_SUPER)", "",
                  f"{w['n_nodes']} test assets, mean PSNR {w['psnr_mean']:.1f} dB. Spoofed watermark accepted "
                  f"(registered id copied onto an unrelated image): {fmt_ci(w['spoof_accepted'])}.", "",
                  "| Transformation | Correct id decoded |", "|---|---|"]
            for lab, v in w["decode_rate"].items():
                L.append(f"| {lab} | {fmt_ci(v)} |")
        if "adversarial" in r:
            a = r["adversarial"]
            L += ["", "### Adversarial evasion of PDQ (white-box DCT attack, PSNR >= 32 dB)", "",
                  f"- PDQ evaded: {fmt_ci(a['pdq_evaded'])} of {a['n']} images"
                  + (f" (mean PSNR {a['mean_psnr_of_evasions']:.1f} dB)" if a['mean_psnr_of_evasions'] else "")]
            if "sscd_still_detects_evaded" in a:
                L.append(f"- Of the evasions, SSCD still matches the source: {fmt_ci(a['sscd_still_detects_evaded'])}")
            if "watermark_survives_evaded" in a:
                L.append(f"- Of the evasions, the watermark still decodes: {fmt_ci(a['watermark_survives_evaded'])}")
        if "end_to_end" in r:
            e = r["end_to_end"]
            L += ["", f"End-to-end check: `Registry.identify()` agreed with the benchmark's vectorised "
                  f"pipeline on {100*e['agreement']:.1f}% of {e['sampled']} sampled queries."]
        L += ["", "Calibrated thresholds: `" + json.dumps(r["calibration"]) + "`", ""]
    if scal:
        L += ["## Scalability (CPU, exact search)", "", "| Registered assets | PDQ numpy | PDQ FAISS | SSCD FAISS |",
              "|---|---|---|---|"]
        for n in scal["binary_numpy_ms"]:
            sv = scal["sscd_flat_ms"].get(n)
            L.append(f"| {int(n):,} | {scal['binary_numpy_ms'][n]:.1f} ms | {scal['binary_faiss_ms'][n]:.1f} ms | "
                     + (f"{sv:.1f} ms" if sv is not None else "-") + " |")
        L += ["", "Per-image cost: " + ", ".join(f"{k} {v:.0f}" for k, v in scal["per_image"].items()), ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["real", "synthetic", "both"], default="real",
                    help="real (default) = SD images + SD-Turbo edits; synthetic needs no downloads")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--no-watermark", action="store_true")
    ap.add_argument("--no-adversarial", action="store_true")
    ap.add_argument("--no-scalability", action="store_true")
    ap.add_argument("--threads", type=int, default=0,
                    help="limit CPU threads (e.g. 4) to keep the machine cool; 0 = all cores")
    ap.add_argument("--lineages", type=int, default=0, help="use only the first N real lineages")
    args = ap.parse_args()
    if args.threads:
        import cv2
        import torch
        torch.set_num_threads(args.threads)
        cv2.setNumThreads(args.threads)
    if args.lineages:
        global MAX_LINEAGES
        MAX_LINEAGES = args.lineages
    OUT.mkdir(exist_ok=True)
    dss = ["real", "synthetic"] if args.dataset == "both" else [args.dataset]
    if "real" in dss and not REAL_DIR.exists():
        log("real lineages not found -> synthetic only (see scripts/make_real_derivatives.py)")
        dss = ["synthetic"]
    res = {}
    for ds in dss:
        res[ds] = run(ds, args.quick, do_wm=not args.no_watermark and ds == "real",
                      do_adv=not args.no_adversarial and ds == "real")
        # save after every dataset, so an interruption never loses finished work
        partial = {d: {k: v for k, v in r.items() if k != "_plots"} for d, r in res.items()}
        (OUT / "results_partial.json").write_text(json.dumps(partial, indent=1, default=float),
                                                  encoding="utf-8")
    scal = None if args.no_scalability else scalability(args.quick)
    plots(res, scal)
    md = markdown(res, scal)
    (OUT / "results.md").write_text(md, encoding="utf-8")
    clean = {ds: {k: v for k, v in r.items() if k != "_plots"} for ds, r in res.items()}
    (OUT / "results.json").write_text(json.dumps({"datasets": clean, "scalability": scal}, indent=1,
                                                 default=float), encoding="utf-8")
    (OUT / "results_partial.json").unlink(missing_ok=True)
    if "real" in res and not args.quick:
        cal = res["real"]["calibration"]
        (OUT / "calibration.json").write_text(json.dumps({
            "source": "evaluate.py, real data, validation split",
            "thresholds": cal}, indent=1), encoding="utf-8")
        log("wrote results/calibration.json")
    print(md)


if __name__ == "__main__":
    main()
