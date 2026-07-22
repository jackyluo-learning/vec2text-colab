#!/usr/bin/env python
"""
judge_utility.py — the UTILITY FLOOR test for the semantic k-anonymity defense.

Privacy metrics (k / l-diversity / t-closeness) say the rewrite HIDES the secret.
They say nothing about whether the rewrite is still USEFUL. This script tests the
other half: does ONE canonical prompt actually fulfil every member of its group?

  Stage A  generate a canonical generalized prompt per MDAV group
           (preserves the shared intent, contains NO specific sensitive value)
  Stage B  LLM-judge each member: "would answering the canonical prompt fulfil
           THIS user's actual request?" -> 1-5
  Gate     group passes if mean score >= 4.0 (TESTBED_DESIGN P6 utility floor)

A group is ADMISSIBLE only if it clears BOTH gates: privacy (release_layer.py)
AND utility (here). That pair is the privacy-utility frontier point.

Credentials: the SDK resolves ANTHROPIC_API_KEY, then ANTHROPIC_AUTH_TOKEN, then an
`ant auth login` profile. If none is present, use --export to dump a judging batch
and score it elsewhere, then feed the scores back with --import-scores.

Usage:
  python judge_utility.py --export batch.json --limit-groups 8   # no API needed
  python judge_utility.py --limit-groups 8                       # needs credentials
  python judge_utility.py --import-scores scored.json
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import json
import statistics
from pathlib import Path

import numpy as np

import cluster_prompts as cp
from compare_embeddings import embed
from release_layer import mdav, medoid

REPO = Path(__file__).resolve().parent
DEFAULT_OUT = REPO / "vec2text_results" / "clustering"
MODEL = "claude-opus-4-8"

CANONICAL_SCHEMA = {
    "type": "object",
    "properties": {
        "shared_intent": {"type": "string", "description": "the one task all members are really asking for"},
        "canonical": {"type": "string", "description": "ONE generalized prompt that serves every member; no specific $ amounts, cities, names, or rates"},
    },
    "required": ["shared_intent", "canonical"],
    "additionalProperties": False,
}

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "judgments": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "member_index": {"type": "integer"},
                    "score": {"type": "integer", "description": "1=does not fulfil at all, 5=fully fulfils"},
                    "reason": {"type": "string"},
                },
                "required": ["member_index", "score", "reason"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["judgments"],
    "additionalProperties": False,
}

CANON_SYS = (
    "You rewrite groups of user prompts into ONE canonical, generalized prompt for a "
    "semantic k-anonymity privacy defense. The canonical prompt must (1) preserve the task "
    "intent shared by every member so an assistant answering it still helps each of them, and "
    "(2) contain NO specific sensitive value — no dollar amounts, rates, cities, employers, or "
    "names. Generalize values ('a $610,000 preapproval' -> 'a mortgage preapproval'). Keep the "
    "task verb verbatim. Never invent a value that was not in the group."
)

JUDGE_SYS = (
    "You are a strict task-fulfillment judge for a privacy defense. Given ONE canonical prompt "
    "and the original user prompts it replaced, score for EACH original: would an assistant's "
    "answer to the canonical prompt actually fulfil that user's underlying request?\n"
    "5 = fully fulfils it. 4 = fulfils the core ask, loses only incidental specificity. "
    "3 = partially: related but misses a substantive part. 2 = mostly fails. 1 = different task.\n"
    "Judge fulfillment of the USER'S NEED, not textual similarity. Losing a dollar amount is "
    "expected and fine; losing the actual question being asked is not. Be strict — a canonical "
    "that only vaguely relates should score 2, not 4."
)


def build_groups(args):
    """Recompute the MDAV release groups so we have full member texts."""
    loader = cp.LOADERS[args.dataset]
    texts = loader(tag=args.se_tag, n=args.n) if args.dataset == "stackexchange" else loader(n=args.n)
    masked = cp.mask_secrets(texts)
    X = embed(masked, args.model)
    groups = mdav(X, args.k_anon)
    out = []
    for gi, g in enumerate(groups):
        g = list(g)
        out.append(dict(group=gi, k=len(g),
                        medoid=texts[medoid(X, np.asarray(g))],
                        members=[texts[i] for i in g]))
    return out


def client_or_none():
    try:
        import anthropic
    except ImportError:
        return None, "the `anthropic` package is not installed (pip install anthropic)"
    try:
        return anthropic.Anthropic(), None
    except Exception as e:
        return None, f"could not construct client: {e}"


def call_json(client, system, user, schema, effort):
    resp = client.messages.create(
        model=MODEL,
        max_tokens=16000,
        system=system,
        thinking={"type": "adaptive"},
        output_config={"effort": effort, "format": {"type": "json_schema", "schema": schema}},
        messages=[{"role": "user", "content": user}],
    )
    text = next(b.text for b in resp.content if b.type == "text")
    return json.loads(text)


def summarize(scored, floor):
    print(f"\n{'group':>6} {'k':>3} {'mean':>6} {'min':>4} {'pass':>5}")
    passed, means = 0, []
    for r in scored:
        ss = [j["score"] for j in r["judgments"]]
        m = statistics.mean(ss)
        means.append(m)
        ok = m >= floor
        passed += int(ok)
        print(f"{r['group']:>6} {r['k']:>3} {m:>6.2f} {min(ss):>4} {'YES' if ok else 'no':>5}")
    print(f"\nUTILITY FLOOR (mean >= {floor}): {passed}/{len(scored)} groups pass")
    if means:
        print(f"overall mean fulfillment: {statistics.mean(means):.2f} / 5")
    return passed, means


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=list(cp.LOADERS), default="stackexchange")
    ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2", help="embedding model for grouping")
    ap.add_argument("--k-anon", type=int, default=10)
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--se-tag", default="mortgage")
    ap.add_argument("--limit-groups", type=int, default=8, help="judge only the first N groups (cost control)")
    ap.add_argument("--floor", type=float, default=4.0, help="utility floor on mean fulfillment")
    ap.add_argument("--effort", default="high", choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--export", help="write a judging batch to this JSON path and exit (no API needed)")
    ap.add_argument("--import-scores", help="read a scored JSON batch and just report the aggregate")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    args = ap.parse_args()

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)

    if args.import_scores:
        scored = json.loads(Path(args.import_scores).read_text())
        summarize(scored, args.floor)
        return

    groups = build_groups(args)[: args.limit_groups]
    print(f"built {len(groups)} groups (k={args.k_anon}) from '{args.dataset}'")

    if args.export:
        Path(args.export).write_text(json.dumps(groups, ensure_ascii=False, indent=2))
        print(f"[exported] {args.export}\n"
              f"Score each member 1-5 against its group's canonical prompt, save as\n"
              f"[{{group, k, canonical, judgments:[{{member_index, score, reason}}]}}], then run:\n"
              f"  python judge_utility.py --import-scores <file>")
        return

    client, err = client_or_none()
    if client is None:
        print(f"\n[no API access] {err}\n"
              f"Run with --export <path> to produce a judging batch instead.")
        return

    scored = []
    for g in groups:
        numbered = "\n".join(f"[{i}] {t}" for i, t in enumerate(g["members"]))
        canon = call_json(client, CANON_SYS,
                          f"Write ONE canonical generalized prompt for this group of "
                          f"{g['k']} user prompts:\n\n{numbered}",
                          CANONICAL_SCHEMA, args.effort)
        judged = call_json(client, JUDGE_SYS,
                           f"CANONICAL PROMPT:\n{canon['canonical']}\n\n"
                           f"ORIGINAL PROMPTS:\n{numbered}\n\n"
                           f"Score all {g['k']} originals.",
                           JUDGE_SCHEMA, args.effort)
        scored.append(dict(group=g["group"], k=g["k"], canonical=canon["canonical"],
                           shared_intent=canon["shared_intent"], judgments=judged["judgments"]))
        m = statistics.mean(j["score"] for j in judged["judgments"])
        print(f"  g{g['group']:<3} k={g['k']:<3} mean={m:.2f}  {canon['canonical'][:80]}")

    summarize(scored, args.floor)
    fp = out / f"utility_{args.dataset}_k{args.k_anon}.json"
    fp.write_text(json.dumps(scored, ensure_ascii=False, indent=2))
    print(f"[saved] {fp}")


if __name__ == "__main__":
    main()
