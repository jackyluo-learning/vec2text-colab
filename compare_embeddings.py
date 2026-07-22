#!/usr/bin/env python
"""
compare_embeddings.py — compare how well different sentence-embedding models SEPARATE
home-buying prompts under k-means, and draw a side-by-side 2D visualization.

Produces one combined figure:
  top-left   silhouette vs k for every model (higher = better separated; the headline metric)
  top-right  Davies-Bouldin vs k for every model (lower = better)
  bottom row one 2D UMAP scatter per model at a fixed k, clusters colored + labeled with
             their top c-TF-IDF term, titled with that model's silhouette at k

Same dataset + same k across models = an apples-to-apples separation comparison. Each model
gets its OWN UMAP projection (embeddings live in different spaces); we are comparing how
cleanly each embedding's k-means clusters fall apart, not aligning the coordinates.

Usage:
  python compare_embeddings.py --dataset realestate --k 12
  python compare_embeddings.py --dataset stackexchange --se-tag mortgage --n 400 --k 10 \
         --models sentence-transformers/all-MiniLM-L6-v2 intfloat/e5-base-v2 BAAI/bge-base-en-v1.5
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import re
from pathlib import Path

import numpy as np

import cluster_prompts as cp  # reuse the loaders / masking from the main script

REPO = Path(__file__).resolve().parent
DEFAULT_OUT = REPO / "vec2text_results" / "clustering"

DEFAULT_MODELS = [
    "sentence-transformers/all-MiniLM-L6-v2",
    "intfloat/e5-base-v2",
    "BAAI/bge-base-en-v1.5",
]


def embed(texts, model_name):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_name)
    prefix = "query: " if "e5" in model_name.lower() else ""   # e5 wants a query prefix; bge/gte don't
    inp = [prefix + t for t in texts] if prefix else texts
    emb = model.encode(inp, normalize_embeddings=True, show_progress_bar=False, batch_size=64)
    return np.asarray(emb, dtype=np.float32)


def top_terms_per_cluster(texts, labels, k, n=1):
    from sklearn.feature_extraction.text import TfidfVectorizer
    tfv = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=2)
    T = tfv.fit_transform(texts)
    feats = np.array(tfv.get_feature_names_out())
    out = {}
    for c in range(k):
        idx = np.where(labels == c)[0]
        if len(idx) == 0:
            out[c] = f"c{c}"
            continue
        sub = np.asarray(T[idx].mean(axis=0)).ravel()
        out[c] = " / ".join(feats[j] for j in sub.argsort()[::-1][:n])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=list(cp.LOADERS), default="realestate")
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--k", type=int, default=12, help="fixed k for the scatter panels")
    ap.add_argument("--k-range", type=int, nargs=2, metavar=("LO", "HI"), default=[4, 20])
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--mask", action="store_true")
    ap.add_argument("--se-tag", default="mortgage")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    args = ap.parse_args()

    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score, davies_bouldin_score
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

    # load once
    loader = cp.LOADERS[args.dataset]
    texts = loader(tag=args.se_tag, n=args.n) if args.dataset == "stackexchange" else loader(n=args.n)
    emb_texts = cp.mask_secrets(texts) if args.mask else texts
    print(f"loaded {len(texts)} prompts from '{args.dataset}'; comparing {len(args.models)} models at k={args.k}")

    lo, hi = args.k_range
    ks = list(range(lo, hi + 1))
    per_model = {}
    for m in args.models:
        print(f"\n=== {m} ===")
        X = embed(emb_texts, m)
        sils, dbs = [], []
        for kk in ks:
            lab = KMeans(n_clusters=kk, n_init=10, random_state=0).fit_predict(X)
            sils.append(silhouette_score(X, lab, metric="cosine"))
            dbs.append(davies_bouldin_score(X, lab))
        kmf = KMeans(n_clusters=args.k, n_init=10, random_state=0).fit(X)
        sil_k = silhouette_score(X, kmf.labels_, metric="cosine")
        P = project(X)
        per_model[m] = dict(sils=sils, dbs=dbs, sil_k=sil_k, labels=kmf.labels_, P=P,
                            terms=top_terms_per_cluster(texts, kmf.labels_, args.k),
                            min_size=int(np.bincount(kmf.labels_, minlength=args.k).min()))
        print(f"  silhouette@k={args.k}: {sil_k:.3f}   min_cluster_size: {per_model[m]['min_size']}")

    # ---- figure ----
    nmod = len(args.models)
    fig = plt.figure(figsize=(6 * nmod, 11))
    gs = fig.add_gridspec(2, nmod, height_ratios=[0.8, 1.2], hspace=0.28, wspace=0.18)

    axS = fig.add_subplot(gs[0, : max(1, nmod // 2 + nmod % 2)])
    axD = fig.add_subplot(gs[0, max(1, nmod // 2 + nmod % 2):]) if nmod >= 2 else None
    for m in args.models:
        short = Path(m).name
        axS.plot(ks, per_model[m]["sils"], marker="o", label=short)
        if axD:
            axD.plot(ks, per_model[m]["dbs"], marker="o", label=short)
    axS.axvline(args.k, ls="--", c="gray", lw=1)
    axS.set_title("Silhouette vs k  (higher = better separation)")
    axS.set_xlabel("k"); axS.set_ylabel("silhouette (cosine)"); axS.legend(fontsize=8); axS.grid(alpha=0.3)
    if axD:
        axD.axvline(args.k, ls="--", c="gray", lw=1)
        axD.set_title("Davies-Bouldin vs k  (lower = better)")
        axD.set_xlabel("k"); axD.set_ylabel("davies-bouldin"); axD.legend(fontsize=8); axD.grid(alpha=0.3)

    for i, m in enumerate(args.models):
        ax = fig.add_subplot(gs[1, i])
        d = per_model[m]
        ax.scatter(d["P"][:, 0], d["P"][:, 1], c=d["labels"], cmap="tab20", s=14, alpha=0.8)
        # label each cluster centroid (in projection space) with its top term
        for c in range(args.k):
            idx = np.where(d["labels"] == c)[0]
            if len(idx) == 0:
                continue
            cx, cy = d["P"][idx, 0].mean(), d["P"][idx, 1].mean()
            ax.text(cx, cy, d["terms"][c], fontsize=7, weight="bold", ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.65))
        ax.set_title(f"{Path(m).name}\n{proj_name}  ·  silhouette@k={args.k}: {d['sil_k']:.3f}  ·  min_size={d['min_size']}",
                     fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])

    fig.suptitle(f"Embedding separation comparison — dataset={args.dataset}, n={len(texts)}, k={args.k}"
                 + (" (secrets masked)" if args.mask else ""), fontsize=13, y=0.995)

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    png = out / f"compare_{args.dataset}_k{args.k}{'_masked' if args.mask else ''}.png"
    fig.savefig(png, dpi=140, bbox_inches="tight")
    print(f"\n[saved figure] {png}")

    # small text summary
    print("\nSEPARATION SUMMARY (silhouette@k, higher better):")
    for m in sorted(args.models, key=lambda m: -per_model[m]["sil_k"]):
        print(f"  {per_model[m]['sil_k']:.3f}  {m}   (min_cluster_size={per_model[m]['min_size']})")


if __name__ == "__main__":
    main()
