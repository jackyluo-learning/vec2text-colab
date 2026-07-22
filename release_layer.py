#!/usr/bin/env python
"""
release_layer.py — the PRODUCTION anonymization layer for the semantic k-anonymity defense.

Discovery (cluster_prompts.py / compare_*.py) just studies structure. This layer must carry the
actual privacy GUARANTEE for every prompt it releases:

  1. mask the known secret span (<AMOUNT>/<PCT>/<NUM>) and embed  -> group on INTENT, not the secret
  2. MDAV microaggregation with a HARD minimum group size k        -> every group has >= k members
     (plain k-means does NOT guarantee this; we show it producing sub-k / singleton groups)
  3. per group, measure the privacy quantities the defense claims:
       k            group size (k-anonymity)
       l-diversity  # of distinct global price-bins present among members that disclose an amount
       t-closeness  Wasserstein/EMD (in log10-$) between the group's amount distribution and the
                    global one  (lower = the group looks like the whole population = better hidden)
  4. emit a canonical (generalized) prompt per group  -- here a masked MEDOID stand-in; the real
     system would LLM-generalize it. Every member is "released" as this one string.

Why MDAV and not k-means at the release layer: k-anonymity is a per-group minimum-SIZE constraint
with variable granularity; k-means controls the group COUNT and leaves no size floor. MDAV (Domingo-
Ferrer & Mateo-Sanz) builds groups of size k..2k-1 by construction, so the floor holds by design.

Usage:
  python release_layer.py --dataset stackexchange --se-tag mortgage --n 400 --k-anon 10
  python release_layer.py --dataset houseqs --k-anon 8 --l 2 --t 0.35
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import json
import re
from pathlib import Path

import numpy as np

import cluster_prompts as cp
from compare_embeddings import embed

REPO = Path(__file__).resolve().parent
DEFAULT_OUT = REPO / "vec2text_results" / "clustering"


# --------------------------------------------------------------------------- #
# sensitive attribute = the dollar amounts in a prompt
# --------------------------------------------------------------------------- #
def amounts(text):
    vals = []
    for num, suf in re.findall(r"\$\s?([0-9][0-9,\.]*)\s?([kKmM]?)", text):
        try:
            v = float(num.replace(",", ""))
        except ValueError:
            continue
        if suf.lower() == "k":
            v *= 1e3
        elif suf.lower() == "m":
            v *= 1e6
        if 100 <= v <= 20_000_000:      # drop parse noise ($3) and garbage ($330,000,000,000)
            vals.append(v)
    return vals


def primary_amount(text):
    """One sensitive value per prompt: the largest $ figure (~ price/loan). None if none disclosed."""
    a = amounts(text)
    return max(a) if a else None


# --------------------------------------------------------------------------- #
# MDAV microaggregation — groups of size k..2k-1, minimum size k GUARANTEED
# --------------------------------------------------------------------------- #
def mdav(X, k):
    n = len(X)
    if n < k:
        return [list(range(n))]
    remaining = list(range(n))
    groups = []
    while len(remaining) >= 2 * k:
        idx = np.asarray(remaining)
        centroid = X[idx].mean(axis=0)
        r = idx[np.argmax(((X[idx] - centroid) ** 2).sum(1))]      # farthest from centroid
        d_r = ((X[idx] - X[r]) ** 2).sum(1)
        grp = list(idx[np.argsort(d_r)[:k]])                       # r + its k-1 nearest
        gs = set(grp)
        remaining = [i for i in remaining if i not in gs]
        groups.append(grp)
    groups.append(remaining)                                        # last group, size k..2k-1
    return groups


# --------------------------------------------------------------------------- #
def medoid(X, idx):
    sub = X[idx]
    d = ((sub[:, None, :] - sub[None, :, :]) ** 2).sum(-1)
    return idx[d.sum(1).argmin()]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=list(cp.LOADERS), default="stackexchange")
    ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--k-anon", type=int, default=10, help="minimum group size (k-anonymity)")
    ap.add_argument("--l", type=int, default=2, help="l-diversity target: min distinct price-bins")
    ap.add_argument("--t", type=float, default=0.35, help="t-closeness target: max EMD in log10-$")
    ap.add_argument("--bins", type=int, default=10, help="global price bins for l-diversity")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--se-tag", default="mortgage")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    args = ap.parse_args()

    from sklearn.cluster import KMeans
    from scipy.stats import wasserstein_distance

    # 1. load + sensitive attribute
    loader = cp.LOADERS[args.dataset]
    texts = loader(tag=args.se_tag, n=args.n) if args.dataset == "stackexchange" else loader(n=args.n)
    prim = np.array([primary_amount(t) for t in texts], dtype=object)
    has_amt = np.array([p is not None for p in prim])
    glob = np.array([p for p in prim if p is not None], dtype=float)
    print(f"loaded {len(texts)} prompts; {has_amt.sum()} disclose a $amount "
          f"(median ${np.median(glob):,.0f}, range ${glob.min():,.0f}-${glob.max():,.0f})" if len(glob)
          else f"loaded {len(texts)} prompts; no $amounts (l/t-diversity not applicable)")

    # global bins (quantile) + global log distribution for t-closeness
    if len(glob):
        edges = np.unique(np.quantile(glob, np.linspace(0, 1, args.bins + 1)))
        glob_log = np.log10(glob)
        def bin_of(v):
            return int(np.clip(np.digitize([v], edges[1:-1])[0], 0, len(edges) - 2))
    else:
        edges = None

    # 2. mask secrets -> embed on intent only
    masked = cp.mask_secrets(texts)
    print(f"embedding masked prompts with {args.model} ...")
    X = embed(masked, args.model)

    # 3a. RELEASE partition: MDAV (min size guaranteed)
    groups = mdav(X, args.k_anon)
    sizes = np.array([len(g) for g in groups])
    print(f"\nMDAV -> {len(groups)} groups, sizes {sizes.min()}..{sizes.max()} "
          f"(GUARANTEED min >= k={args.k_anon}: {'OK' if sizes.min() >= args.k_anon else 'VIOLATED'})")

    # 3b. BASELINE: plain k-means with the same number of groups -> show the floor break
    km = KMeans(n_clusters=len(groups), n_init=10, random_state=0).fit(X)
    ksz = np.bincount(km.labels_, minlength=len(groups))
    print(f"plain k-means (same #groups) -> sizes {ksz.min()}..{ksz.max()}; "
          f"{(ksz < args.k_anon).sum()} groups below k, {(ksz == 1).sum()} singletons "
          f"(k=1 = ZERO anonymity)")

    # 4. per-group privacy metrics + canonical prompt
    rows = []
    admissible = 0
    for gi, g in enumerate(groups):
        g = list(g)
        gp = [prim[i] for i in g if prim[i] is not None]
        n_amt = len(gp)
        if n_amt >= 1:
            bins = {bin_of(v) for v in gp}
            l = len(bins)
            t = (wasserstein_distance(np.log10(gp), glob_log) if n_amt >= 1 and len(glob) else float("nan"))
        else:
            l, t = 0, float("nan")
        med = medoid(X, np.asarray(g))
        canonical = cp.mask_secrets([texts[med]])[0]
        ok_k = bool(len(g) >= args.k_anon)
        ok_l = bool(l >= args.l) if n_amt >= args.l else None    # only assessable if enough disclosers
        ok_t = None if np.isnan(t) else bool(t <= args.t)
        # admissible = size floor met AND l/t met where they are assessable
        is_adm = ok_k and (ok_l is None or ok_l) and (ok_t is None or ok_t)
        admissible += int(is_adm)
        rows.append(dict(group=gi, k=len(g), n_with_amount=n_amt, l_diversity=l,
                         t_closeness=(round(t, 3) if not np.isnan(t) else None),
                         ok_k=ok_k, ok_l=ok_l, ok_t=ok_t, admissible=is_adm,
                         canonical=canonical,
                         members=[texts[i][:90] for i in g[:3]]))

    # ---- report ----
    assessable = [r for r in rows if r["n_with_amount"] >= args.l]
    l_ok = sum(1 for r in assessable if r["l_diversity"] >= args.l)
    t_vals = [r["t_closeness"] for r in rows if r["t_closeness"] is not None]
    print(f"\nprivacy summary @ (k={args.k_anon}, l={args.l}, t={args.t}):")
    print(f"  k-anonymity: ALL {len(groups)} groups >= k  (MDAV guarantee)")
    print(f"  l-diversity: {l_ok}/{len(assessable)} assessable groups meet l>={args.l} "
          f"({len(rows)-len(assessable)} groups have <{args.l} disclosers -> not assessable)")
    if t_vals:
        print(f"  t-closeness: median EMD={np.median(t_vals):.3f}, "
              f"{sum(1 for v in t_vals if v <= args.t)}/{len(t_vals)} groups <= t={args.t}")
    print(f"  fully admissible groups: {admissible}/{len(groups)}")

    print("\nsample groups:")
    for r in rows[:4]:
        print(f"  g{r['group']:<3} k={r['k']:<3} amt={r['n_with_amount']:<3} l={r['l_diversity']} "
              f"t={r['t_closeness']} adm={r['admissible']}")
        print(f"       canonical: {r['canonical'][:100]}")

    # ---- save ----
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    tag = f"{args.dataset}_k{args.k_anon}"
    (out / f"groups_release_{tag}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2))
    summary = dict(dataset=args.dataset, model=args.model, k_anon=args.k_anon, l=args.l, t=args.t,
                   n=len(texts), n_groups=len(groups), mdav_min=int(sizes.min()), mdav_max=int(sizes.max()),
                   kmeans_min=int(ksz.min()), kmeans_singletons=int((ksz == 1).sum()),
                   kmeans_below_k=int((ksz < args.k_anon).sum()),
                   l_ok=l_ok, l_assessable=len(assessable),
                   t_median=(float(np.median(t_vals)) if t_vals else None), admissible=admissible)
    (out / f"summary_release_{tag}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))

    # ---- figure: size floor (kmeans vs MDAV) + per-group l-diversity ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    bins_edges = np.arange(0, max(ksz.max(), sizes.max()) + 2) - 0.5
    ax[0].hist(ksz, bins=bins_edges, alpha=0.6, label=f"plain k-means (min={ksz.min()})", color="#C0453B")
    ax[0].hist(sizes, bins=bins_edges, alpha=0.6, label=f"MDAV (min={sizes.min()})", color="#0E7C86")
    ax[0].axvline(args.k_anon, ls="--", c="k", lw=1.2, label=f"k-anon floor = {args.k_anon}")
    ax[0].set_title("Group-size floor: k-means violates it, MDAV guarantees it")
    ax[0].set_xlabel("group size"); ax[0].set_ylabel("# groups"); ax[0].legend(fontsize=8)
    if assessable:
        ls = [r["l_diversity"] for r in assessable]
        ax[1].hist(ls, bins=np.arange(0, max(ls) + 2) - 0.5, color="#0E7C86", alpha=0.8)
        ax[1].axvline(args.l, ls="--", c="#B4741A", lw=1.2, label=f"l target = {args.l}")
        ax[1].set_title(f"l-diversity per MDAV group (distinct price-bins)\n"
                        f"only {len(assessable)}/{len(groups)} groups have >= {args.l} disclosers")
        ax[1].set_xlabel("# distinct price-bins in group"); ax[1].set_ylabel("# groups"); ax[1].legend(fontsize=8)
    else:
        ax[1].text(0.5, 0.5, "no $amounts in this dataset\n(l/t not applicable)", ha="center", va="center")
        ax[1].set_xticks([]); ax[1].set_yticks([])
    fig.suptitle(f"Release layer — {args.dataset} (n={len(texts)}), MDAV k={args.k_anon}", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    png = out / f"release_{tag}.png"
    fig.savefig(png, dpi=140, bbox_inches="tight")
    print(f"\n[saved] groups_release_{tag}.json, summary_release_{tag}.json, {png.name}")


if __name__ == "__main__":
    main()
