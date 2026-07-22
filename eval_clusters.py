#!/usr/bin/env python
"""
eval_clusters.py — score intent clustering with EXTERNAL agreement instead of silhouette.

Silhouette is an internal/geometric index: it only rewards compact spherical blobs and
structurally favors k-means's own assumption. It says nothing about whether a cluster is a
meaningful INTENT class — which is the only thing the semantic k-anonymity defense cares about.

So we use StackExchange's HUMAN TAGS as ground-truth intent labels and measure whether the
clustering recovers them:

  V-measure  harmonic mean of homogeneity & completeness (the MTEB clustering metric)
  AMI        adjusted mutual information (chance-corrected: 0 = random)
  ARI        adjusted Rand index          (chance-corrected: 0 = random)
  purity     fraction of points in their cluster's majority tag (interpretable, NOT chance-
             corrected -> we subtract an empirical permutation baseline, per TESTBED_DESIGN P2)
  tag-Jaccard within-cluster mean Jaccard overlap of full tag SETS (multi-label friendly),
             also reported minus its permutation baseline

Label = the RAREST of the target tags present on a question (most informative single label).

Usage:
  python eval_clusters.py                       # 3 models, default home-buying tag set
  python eval_clusters.py --k 8 --n-per-tag 120
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import collections
import json
from pathlib import Path

import numpy as np

import cluster_prompts as cp
from compare_embeddings import embed

REPO = Path(__file__).resolve().parent
DEFAULT_OUT = REPO / "vec2text_results" / "clustering"

DEFAULT_TAGS = ["mortgage", "first-time-home-buyer", "down-payment", "refinance",
                "real-estate", "home-insurance", "property-taxes", "credit-score"]
DEFAULT_MODELS = ["sentence-transformers/all-MiniLM-L6-v2",
                  "intfloat/e5-base-v2",
                  "BAAI/bge-base-en-v1.5"]


def purity(labels_true, labels_pred):
    tot = 0
    for c in set(labels_pred):
        idx = [i for i, p in enumerate(labels_pred) if p == c]
        if not idx:
            continue
        tot += collections.Counter(labels_true[i] for i in idx).most_common(1)[0][1]
    return tot / len(labels_true)


def tag_jaccard(tagsets, labels_pred, rng, max_pairs=4000):
    """Mean within-cluster Jaccard overlap of full tag sets."""
    sims, n = [], len(tagsets)
    by = collections.defaultdict(list)
    for i, c in enumerate(labels_pred):
        by[c].append(i)
    for c, idx in by.items():
        if len(idx) < 2:
            continue
        pairs = [(a, b) for ai, a in enumerate(idx) for b in idx[ai + 1:]]
        if len(pairs) > max_pairs // max(1, len(by)):
            sel = rng.choice(len(pairs), size=max_pairs // max(1, len(by)), replace=False)
            pairs = [pairs[s] for s in sel]
        for a, b in pairs:
            u = tagsets[a] | tagsets[b]
            sims.append(len(tagsets[a] & tagsets[b]) / len(u) if u else 0.0)
    return float(np.mean(sims)) if sims else 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tags", nargs="+", default=DEFAULT_TAGS)
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--n-per-tag", type=int, default=100)
    ap.add_argument("--k", type=int, default=None, help="fixed k (default: #labels)")
    ap.add_argument("--k-range", type=int, nargs=2, metavar=("LO", "HI"), default=[4, 16])
    ap.add_argument("--mask", action="store_true", default=True)
    ap.add_argument("--no-mask", dest="mask", action="store_false")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    args = ap.parse_args()

    from sklearn.cluster import KMeans
    from sklearn.metrics import (v_measure_score, adjusted_mutual_info_score,
                                 adjusted_rand_score, silhouette_score)

    rng = np.random.default_rng(0)

    # ---- data + human-tag labels ----
    recs = cp.load_stackexchange_tagged(args.tags, n_per_tag=args.n_per_tag)
    target = set(args.tags)
    freq = collections.Counter(t for r in recs for t in r["tags"] if t in target)
    def label_of(r):
        cand = [t for t in r["tags"] if t in target]
        return min(cand, key=lambda t: freq[t]) if cand else r["fetched_under"]
    texts = [r["text"] for r in recs]
    y = np.array([label_of(r) for r in recs])
    tagsets = [set(r["tags"]) for r in recs]
    dist = collections.Counter(y)
    print(f"\n{len(texts)} questions, {len(dist)} human-tag labels")
    for t, c in dist.most_common():
        print(f"   {t:<24} {c}")

    k_fixed = args.k or len(dist)
    emb_texts = cp.mask_secrets(texts) if args.mask else texts
    print(f"\nclustering at k={k_fixed} (mask={args.mask}); scoring vs human tags\n")

    # permutation (chance) baselines for the non-adjusted metrics
    def chance(labels_pred, reps=20):
        ps, js = [], []
        for _ in range(reps):
            perm = rng.permutation(len(y))
            ps.append(purity(y[perm], labels_pred))
            js.append(tag_jaccard([tagsets[i] for i in perm], labels_pred, rng))
        return float(np.mean(ps)), float(np.mean(js))

    results = {}
    hdr = f"{'model':<34}{'V-meas':>8}{'AMI':>8}{'ARI':>8}{'purity':>9}{'-chance':>9}{'tagJac':>8}{'-chance':>9}{'silh':>8}"
    print(hdr); print("-" * len(hdr))
    for m in args.models:
        X = embed(emb_texts, m)
        lab = KMeans(n_clusters=k_fixed, n_init=10, random_state=0).fit_predict(X)
        v = v_measure_score(y, lab); ami = adjusted_mutual_info_score(y, lab)
        ari = adjusted_rand_score(y, lab)
        pur = purity(y, lab); tj = tag_jaccard(tagsets, lab, rng)
        pc, jc = chance(lab)
        sil = silhouette_score(X, lab, metric="cosine")
        results[m] = dict(v=v, ami=ami, ari=ari, purity=pur, purity_chance=pc,
                          tag_jaccard=tj, tag_jaccard_chance=jc, silhouette=sil)
        print(f"{Path(m).name:<34}{v:>8.3f}{ami:>8.3f}{ari:>8.3f}{pur:>9.3f}"
              f"{pur-pc:>+9.3f}{tj:>8.3f}{tj-jc:>+9.3f}{sil:>8.3f}")

        # sweep k with the external metric (replaces the silhouette-vs-k curve)
        sweep = {}
        for kk in range(args.k_range[0], args.k_range[1] + 1):
            l2 = KMeans(n_clusters=kk, n_init=10, random_state=0).fit_predict(X)
            sweep[kk] = dict(v=v_measure_score(y, l2), ami=adjusted_mutual_info_score(y, l2),
                             sil=silhouette_score(X, l2, metric="cosine"))
        results[m]["sweep"] = sweep

    best_ext = max(results, key=lambda m: results[m]["ami"])
    best_sil = max(results, key=lambda m: results[m]["silhouette"])
    print(f"\nbest by AMI (external, meaningful): {Path(best_ext).name}")
    print(f"best by silhouette (internal, geometry): {Path(best_sil).name}")
    if best_ext != best_sil:
        print("  -> the two metrics DISAGREE: silhouette was ranking the wrong thing.")

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    (out / "eval_external_metrics.json").write_text(json.dumps(
        {Path(m).name: {kk: vv for kk, vv in r.items() if kk != "sweep"} for m, r in results.items()},
        ensure_ascii=False, indent=2))

    # ---- figure: external metric vs k (per model) + silhouette for contrast ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    ks = sorted(next(iter(results.values()))["sweep"])
    for m in args.models:
        s = results[m]["sweep"]
        ax[0].plot(ks, [s[kk]["ami"] for kk in ks], marker="o", label=Path(m).name)
        ax[1].plot(ks, [s[kk]["sil"] for kk in ks], marker="o", label=Path(m).name)
    ax[0].axvline(k_fixed, ls="--", c="gray", lw=1)
    ax[0].set_title("AMI vs human tags  (external — what we now use)")
    ax[0].set_xlabel("k"); ax[0].set_ylabel("adjusted mutual information"); ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)
    ax[1].axvline(k_fixed, ls="--", c="gray", lw=1)
    ax[1].set_title("silhouette  (internal geometry — deprecated as headline)")
    ax[1].set_xlabel("k"); ax[1].set_ylabel("silhouette (cosine)"); ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
    fig.suptitle(f"External vs internal cluster validity — StackExchange money, n={len(texts)}, "
                 f"{len(dist)} human tags", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    png = out / "eval_external_vs_silhouette.png"
    fig.savefig(png, dpi=140, bbox_inches="tight")
    print(f"[saved] {png}")


if __name__ == "__main__":
    main()
