#!/usr/bin/env python
"""
compare_mask.py — does masking the sensitive spans BEFORE embedding change the k-means clusters?

The semantic k-anonymity design says: mask the known secret span (<AMOUNT>/<PCT>/<NUM>) before
embedding so clustering keys on INTENT, not the secret value (otherwise "$1M house" and "$600k
house" separate by price and you destroy l-diversity). This script tests, on one dataset + one
model, how much that masking actually moves the partition:

  - embeds raw vs masked, runs k-means(k) on each
  - ARI(raw_labels, masked_labels): ~1.0 => masking barely changes clusters (secret wasn't driving
    them; masking is a cheap safety net). Low ARI => the secret WAS shaping clusters (masking matters).
  - draws raw | masked 2D UMAP side by side, clusters labeled by top c-TF-IDF term
  - reports silhouette for each and confirms $-amounts are gone after masking

Usage:
  python compare_mask.py --dataset stackexchange --se-tag mortgage --n 400 --k 10 \
         --model BAAI/bge-base-en-v1.5
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import re
from pathlib import Path

import numpy as np

import cluster_prompts as cp
from compare_embeddings import embed, top_terms_per_cluster

REPO = Path(__file__).resolve().parent
DEFAULT_OUT = REPO / "vec2text_results" / "clustering"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=list(cp.LOADERS), default="stackexchange")
    ap.add_argument("--model", default="BAAI/bge-base-en-v1.5")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--se-tag", default="mortgage")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    args = ap.parse_args()

    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score, adjusted_rand_score
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    try:
        import umap
        def project(X):
            return umap.UMAP(n_neighbors=15, min_dist=0.1, metric="cosine", random_state=42).fit_transform(X)
        proj_name = "UMAP"
    except Exception:
        from sklearn.decomposition import PCA
        def project(X):
            return PCA(n_components=2, random_state=0).fit_transform(X)
        proj_name = "PCA"

    loader = cp.LOADERS[args.dataset]
    texts = loader(tag=args.se_tag, n=args.n) if args.dataset == "stackexchange" else loader(n=args.n)
    masked = cp.mask_secrets(texts)
    n_amt_raw = sum(len(re.findall(r"\$[0-9][0-9,]*", t)) for t in texts)
    n_amt_msk = sum(len(re.findall(r"\$[0-9][0-9,]*", t)) for t in masked)
    print(f"loaded {len(texts)} prompts; $amounts before mask={n_amt_raw}, after={n_amt_msk}")

    variants = {}
    for name, txt in [("raw", texts), ("masked", masked)]:
        X = embed(txt, args.model)
        km = KMeans(n_clusters=args.k, n_init=10, random_state=0).fit(X)
        variants[name] = dict(
            X=X, labels=km.labels_,
            sil=silhouette_score(X, km.labels_, metric="cosine"),
            P=project(X), terms=top_terms_per_cluster(texts, km.labels_, args.k),
            min_size=int(np.bincount(km.labels_, minlength=args.k).min()))
        print(f"  {name:7s} silhouette={variants[name]['sil']:.3f}  min_cluster_size={variants[name]['min_size']}")

    ari = adjusted_rand_score(variants["raw"]["labels"], variants["masked"]["labels"])
    print(f"\nARI(raw, masked) = {ari:.3f}   "
          f"({'masking barely moves the partition' if ari > 0.6 else 'masking materially changes the partition'})")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6.5))
    for ax, name in zip(axes, ["raw", "masked"]):
        d = variants[name]
        ax.scatter(d["P"][:, 0], d["P"][:, 1], c=d["labels"], cmap="tab10", s=16, alpha=0.8)
        for c in range(args.k):
            idx = np.where(d["labels"] == c)[0]
            if len(idx) == 0:
                continue
            cx, cy = d["P"][idx, 0].mean(), d["P"][idx, 1].mean()
            ax.text(cx, cy, d["terms"][c], fontsize=8, weight="bold", ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.7))
        ax.set_title(f"{name.upper()}  ·  {proj_name}  ·  silhouette={d['sil']:.3f}  ·  min_size={d['min_size']}",
                     fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f"Masking effect on clustering — {args.dataset} (n={len(texts)}), {Path(args.model).name}, "
                 f"k={args.k}   ·   ARI(raw,masked)={ari:.3f}", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    png = out / f"mask_{args.dataset}_k{args.k}_{Path(args.model).name}.png"
    fig.savefig(png, dpi=140, bbox_inches="tight")
    print(f"[saved figure] {png}")


if __name__ == "__main__":
    main()
