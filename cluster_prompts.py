#!/usr/bin/env python
"""
cluster_prompts.py — pull a home-buying question dataset and run k-means intent clustering.

This is the bottom-up "intent taxonomy" step for the semantic k-anonymity defense:
embed each prompt, cluster with k-means, and inspect what the clusters look like
(size, top terms, example members). NOTE: k-means here is a DISCOVERY tool, not a
k-anonymity release mechanism (it does not guarantee a minimum group size); see the
`--report` output which prints the smallest cluster so you can see that gap.

Embedding: dense sentence-transformer, L2-normalized -> Euclidean k-means == spherical/cosine
k-means (matches how the encoder measures similarity). Default model all-MiniLM-L6-v2 is a
fast, cached baseline; swap to intfloat/e5-base-v2 or BAAI/bge-base-en-v1.5 via --model for
stronger separation. TF-IDF is intentionally NOT used (collapses to surface form on real Qs).

Datasets:
  realestate    HF andy-grxwth/realestate-instructions (~1.1k, ungated) — purest buying Qs
  houseqs       local datasets/500_easy_houseqs_questions.json (synthetic, template-generated)
  stackexchange money.stackexchange.com questions via the public Stack Exchange API

Examples:
  python cluster_prompts.py --dataset realestate --k-range 4 20
  python cluster_prompts.py --dataset realestate --k 8 --plot
  python cluster_prompts.py --dataset stackexchange --se-tag mortgage --n 400 --k-range 5 15
  python cluster_prompts.py --dataset houseqs --model intfloat/e5-base-v2 --mask

Env: needs sentence-transformers + scikit-learn (+ datasets for the HF loader, matplotlib for --plot).
The OpenMP guards below avoid a libomp crash when torch + sklearn share the process on macOS.
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent
DEFAULT_OUT = REPO / "vec2text_results" / "clustering"


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #
def load_realestate(n=None):
    """HF andy-grxwth/realestate-instructions -> list[str]."""
    try:
        from datasets import load_dataset
        ds = load_dataset("andy-grxwth/realestate-instructions", split="train")
        texts = [r.strip() for r in ds["instruction"] if isinstance(r, str) and r.strip()]
    except Exception as e:
        # fallback: download parquet directly (no `datasets` lib needed)
        print(f"[load_realestate] datasets lib failed ({e}); falling back to hub parquet", file=sys.stderr)
        import pandas as pd
        from huggingface_hub import hf_hub_download
        fp = hf_hub_download("andy-grxwth/realestate-instructions",
                             filename="data/train-00000-of-00001.parquet", repo_type="dataset")
        df = pd.read_parquet(fp)
        col = "instruction" if "instruction" in df.columns else df.columns[0]
        texts = [str(x).strip() for x in df[col].tolist() if str(x).strip()]
    return texts[:n] if n else texts


def load_houseqs(n=None):
    """Local synthetic set already in the repo."""
    fp = REPO / "datasets" / "500_easy_houseqs_questions.json"
    texts = json.loads(fp.read_text())
    return texts[:n] if n else texts


def load_stackexchange(tag="mortgage", n=300, site="money"):
    """Pull question TITLES+bodies from a Stack Exchange site via the public API.

    No auth needed for modest volume. Returns title (+ short body) strings. HTML is stripped.
    """
    import time
    import urllib.request
    import urllib.parse
    import gzip
    import html as htmllib

    def strip_html(s):
        s = re.sub(r"<[^>]+>", " ", s or "")
        return re.sub(r"\s+", " ", htmllib.unescape(s)).strip()

    out, page = [], 1
    while len(out) < n and page <= 25:
        params = {
            "order": "desc", "sort": "votes", "tagged": tag, "site": site,
            "pagesize": 100, "page": page, "filter": "withbody",
        }
        url = "https://api.stackexchange.com/2.3/questions?" + urllib.parse.urlencode(params)
        req = urllib.request.Request(url, headers={"Accept-Encoding": "gzip"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read()
            if resp.headers.get("Content-Encoding") == "gzip":
                raw = gzip.decompress(raw)
            data = json.loads(raw)
        for it in data.get("items", []):
            title = strip_html(it.get("title", ""))
            body = strip_html(it.get("body", ""))[:400]
            if title:
                out.append((title + ". " + body).strip())
        if not data.get("has_more"):
            break
        page += 1
        if data.get("backoff"):
            time.sleep(data["backoff"])
    return out[:n]


def load_stackexchange_tagged(tags, n_per_tag=100, site="money"):
    """Like load_stackexchange but KEEPS each question's human tag list.

    Human tags are ground-truth intent labels -> lets us score clustering with EXTERNAL
    agreement (V-measure/AMI/ARI/purity) instead of the geometry-only silhouette.
    Returns list of dicts: {qid, text, tags, fetched_under}. Deduped by question id.
    """
    import time
    import urllib.request
    import urllib.parse
    import gzip
    import html as htmllib

    def strip_html(s):
        s = re.sub(r"<[^>]+>", " ", s or "")
        return re.sub(r"\s+", " ", htmllib.unescape(s)).strip()

    seen, out = {}, []
    for tag in tags:
        got, page = 0, 1
        while got < n_per_tag and page <= 10:
            params = {"order": "desc", "sort": "votes", "tagged": tag, "site": site,
                      "pagesize": 100, "page": page, "filter": "withbody"}
            url = "https://api.stackexchange.com/2.3/questions?" + urllib.parse.urlencode(params)
            req = urllib.request.Request(url, headers={"Accept-Encoding": "gzip"})
            try:
                with urllib.request.urlopen(req, timeout=30) as resp:
                    raw = resp.read()
                    if resp.headers.get("Content-Encoding") == "gzip":
                        raw = gzip.decompress(raw)
                    data = json.loads(raw)
            except Exception as e:
                print(f"[se] {tag} page {page} failed: {e}")
                break
            items = data.get("items", [])
            if not items:
                break
            for it in items:
                qid = it.get("question_id")
                if qid in seen:
                    continue
                title = strip_html(it.get("title", ""))
                body = strip_html(it.get("body", ""))[:400]
                if not title:
                    continue
                seen[qid] = True
                out.append(dict(qid=qid, text=(title + ". " + body).strip(),
                                tags=it.get("tags", []), fetched_under=tag))
                got += 1
                if got >= n_per_tag:
                    break
            if not data.get("has_more"):
                break
            page += 1
            if data.get("backoff"):
                time.sleep(data["backoff"])
        print(f"[se] tag '{tag}': +{got} (total {len(out)})")
    return out


LOADERS = {"realestate": load_realestate, "houseqs": load_houseqs, "stackexchange": load_stackexchange}


def mask_secrets(texts):
    """Replace the highest-entropy spans with typed placeholders so clustering keys on
    INTENT, not the secret value (dollar amounts, %, standalone big numbers).
    City/name masking needs NER and is intentionally left out here."""
    def m(t):
        t = re.sub(r"\$\s?[0-9][0-9,\.]*\s?[kKmM]?", " <AMOUNT> ", t)
        t = re.sub(r"\b[0-9]+(?:\.[0-9]+)?\s?(?:percent|%)", " <PCT> ", t)
        t = re.sub(r"\b\d{4,}\b", " <NUM> ", t)
        return re.sub(r"\s+", " ", t).strip()
    return [m(t) for t in texts]


# --------------------------------------------------------------------------- #
# Embedding + clustering
# --------------------------------------------------------------------------- #
def embed(texts, model_name):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_name)
    # e5 models expect a "query: " prefix; bge/gte cluster fine on raw text
    prefix = "query: " if "e5" in model_name.lower() else ""
    inp = [prefix + t for t in texts] if prefix else texts
    emb = model.encode(inp, normalize_embeddings=True, show_progress_bar=True, batch_size=64)
    return np.asarray(emb, dtype=np.float32)


def pick_k(X, k_lo, k_hi, seed=0):
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score, davies_bouldin_score
    print(f"\n{'k':>4} {'inertia':>10} {'silhouette':>11} {'davies_bouldin':>15} {'min_size':>9}")
    rows = {}
    for k in range(k_lo, k_hi + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)
        lab = km.labels_
        sil = silhouette_score(X, lab, metric="cosine")
        db = davies_bouldin_score(X, lab)
        sizes = np.bincount(lab, minlength=k)
        rows[k] = dict(inertia=km.inertia_, sil=sil, db=db, min_size=int(sizes.min()), km=km)
        print(f"{k:>4} {km.inertia_:>10.1f} {sil:>11.3f} {db:>15.3f} {int(sizes.min()):>9}")
    best = max(rows, key=lambda k: rows[k]["sil"])
    print(f"\nbest silhouette at k={best} (sil={rows[best]['sil']:.3f}); "
          f"remember: silhouette favors k-means's own spherical bias — cross-check the cluster contents.")
    return best, rows


def cluster_report(texts, X, km, top_terms=10, examples=3):
    from sklearn.feature_extraction.text import TfidfVectorizer
    lab = km.labels_
    k = km.n_clusters
    tfv = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=2)
    T = tfv.fit_transform(texts)
    feats = np.array(tfv.get_feature_names_out())
    lines = []
    sizes = np.bincount(lab, minlength=k)
    lines.append(f"clusters={k}  n={len(texts)}  min_size={int(sizes.min())}  max_size={int(sizes.max())}")
    lines.append(f"(min_size is the k-anonymity-relevant number: any cluster < your target k has too-weak anonymity)\n")
    for c in range(k):
        idx = np.where(lab == c)[0]
        if len(idx) == 0:
            continue
        sub = np.asarray(T[idx].mean(axis=0)).ravel()
        terms = ", ".join(feats[j] for j in sub.argsort()[::-1][:top_terms])
        # members nearest the centroid (cosine, X is L2-normalized)
        cen = km.cluster_centers_[c]
        cen = cen / (np.linalg.norm(cen) + 1e-9)
        sims = X[idx] @ cen
        near = idx[np.argsort(sims)[::-1][:examples]]
        n_amts = len({m for i in idx for m in re.findall(r"\$[0-9][0-9,]*", texts[i])})
        lines.append(f"[c{c}] n={len(idx)}  distinct_$amounts={n_amts}")
        lines.append(f"      top-terms: {terms}")
        for i in near:
            lines.append(f"      · {texts[i][:130]}")
    return "\n".join(lines)


def plot_2d(X, lab, out_png, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    try:
        import umap
        P = umap.UMAP(n_neighbors=15, min_dist=0.1, metric="cosine", random_state=42).fit_transform(X)
    except Exception:
        from sklearn.decomposition import PCA
        P = PCA(n_components=2, random_state=0).fit_transform(X)
    plt.figure(figsize=(8, 6))
    plt.scatter(P[:, 0], P[:, 1], c=lab, cmap="tab20", s=12, alpha=0.8)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_png, dpi=130)
    print(f"[plot] wrote {out_png}")


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=list(LOADERS), default="realestate")
    ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2",
                    help="sentence-transformer id (upgrade: intfloat/e5-base-v2, BAAI/bge-base-en-v1.5)")
    ap.add_argument("--k", type=int, default=None, help="fixed number of clusters (skips k search)")
    ap.add_argument("--k-range", type=int, nargs=2, metavar=("LO", "HI"), default=[4, 20])
    ap.add_argument("--n", type=int, default=None, help="cap number of prompts")
    ap.add_argument("--mask", action="store_true", help="mask $amounts/%/big-numbers before embedding")
    ap.add_argument("--se-tag", default="mortgage", help="stackexchange tag (dataset=stackexchange)")
    ap.add_argument("--plot", action="store_true", help="save a 2D UMAP/PCA scatter of clusters")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1. load
    loader = LOADERS[args.dataset]
    texts = loader(tag=args.se_tag, n=args.n) if args.dataset == "stackexchange" else loader(n=args.n)
    print(f"loaded {len(texts)} prompts from '{args.dataset}'")
    emb_texts = mask_secrets(texts) if args.mask else texts
    if args.mask:
        print("secrets masked before embedding (<AMOUNT>/<PCT>/<NUM>)")

    # 2. embed
    print(f"embedding with {args.model} (L2-normalized -> cosine k-means)")
    X = embed(emb_texts, args.model)

    # 3. choose k / fit
    if args.k:
        from sklearn.cluster import KMeans
        km = KMeans(n_clusters=args.k, n_init=10, random_state=0).fit(X)
        best = args.k
    else:
        best, rows = pick_k(X, args.k_range[0], args.k_range[1])
        km = rows[best]["km"]

    # 4. report + save
    report = cluster_report(texts, X, km)
    print("\n" + "=" * 72 + f"\nCLUSTER REPORT (k={best}, dataset={args.dataset}, model={args.model})\n" + "=" * 72)
    print(report)

    tag = f"{args.dataset}_{best}_{Path(args.model).name}"
    (out / f"report_{tag}.txt").write_text(
        f"dataset={args.dataset} model={args.model} k={best} mask={args.mask}\n\n" + report)
    labels = km.labels_.tolist()
    (out / f"clusters_{tag}.json").write_text(json.dumps(
        [{"text": t, "cluster": c} for t, c in zip(texts, labels)], ensure_ascii=False, indent=2))
    np.save(out / f"embeddings_{tag}.npy", X)
    print(f"\n[saved] {out}/report_{tag}.txt , clusters_{tag}.json , embeddings_{tag}.npy")

    if args.plot:
        plot_2d(X, np.array(labels), out / f"scatter_{tag}.png",
                f"{args.dataset} k={best} ({Path(args.model).name})")


if __name__ == "__main__":
    main()