"""What the optional mLateOn reranker (``vstash/rerank.py``) adds to hybrid search.

Runs vstash's own search with and without the reranker, both with the default
settings of the embedding model, on the two public sets of
``experiments/multilingual_fusion.py``: Belebele questions (same language,
question and passage in different languages, five languages mixed) and invented
codes and surnames, alone and inside a question.

    python -m experiments.rerank_mlateon [--models ...]
    python -m experiments.rerank_mlateon --report

It calls the reranker directly, so a model that fails stops the run instead of
being measured as the hybrid search.

Results go to ``experiments/results/rerank_mlateon.json``. About 10 minutes per
model on an M5 Max, on the CPU.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

from experiments.multilingual_fusion import CASES, MIXED, MODELS, _load, _ndcg, plant_lookups

CANDIDATES = 50
OUT = Path(__file__).parent / "results" / "rerank_mlateon.json"


def _search_all(model: str, texts, vectors, asked: dict) -> dict:
    """Ranked passage numbers without and with the reranker, per question set."""
    from vstash.fusion import keyword_weight
    from vstash.rerank import rerank
    from vstash.store import VstashStore

    out = {}
    with (
        tempfile.TemporaryDirectory() as tmp,
        VstashStore(
            f"{tmp}/s.db", embedding_dim=len(vectors[0]), keyword_weight=keyword_weight(model)
        ) as store,
    ):
        with store.batch_mode(defer_fts=True):
            for i, (text, vec) in enumerate(zip(texts, vectors, strict=True)):
                store.add_document(path=str(i), title=str(i), chunks=[text], embeddings=[vec])
        for name, (queries, query_vectors) in asked.items():
            hybrid, reranked = [], []
            for q, v in zip(queries, query_vectors, strict=True):
                hybrid.append([int(h.path) for h in store.search(v, q, top_k=10)])
                pool = rerank(store, q, store.search(v, q, top_k=CANDIDATES))
                reranked.append([int(h.path) for h in pool[:10]])
            out[name] = {"hybrid": hybrid, "reranked": reranked}
    return out


def run(model: str) -> dict:
    from vstash.embed import embed_query, embed_texts

    passages, questions, relevant = _load()
    docs = {lang: embed_texts(p, model) for lang, p in passages.items()}
    pairs = [(case, q, d) for case, qds in CASES.items() for q, d in qds]
    qvecs = {
        lang: [embed_query(q, model) for q in questions[lang]] for lang in {q for _, q, _ in pairs}
    }
    n = len(passages["es"])
    passages["mixed"] = [passages[MIXED[i % len(MIXED)]][i] for i in range(n)]
    docs["mixed"] = [docs[MIXED[i % len(MIXED)]][i] for i in range(n)]

    scores = {case: {"hybrid": 0.0, "reranked": 0.0} for case in CASES}
    for d_lang in {d for _, _, d in pairs}:
        asked = {f"{case}|{q}": (questions[q], qvecs[q]) for case, q, d in pairs if d == d_lang}
        for name, modes in _search_all(model, passages[d_lang], docs[d_lang], asked).items():
            case = name.split("|")[0]
            for mode, ranked in modes.items():
                scores[case][mode] = scores[case][mode] + np.array(
                    [_ndcg(r, i) for r, i in zip(ranked, relevant, strict=True)]
                ) / len(CASES[case])

    # Questions about the same passage are not independent: resample passages.
    boot = np.random.default_rng(42).integers(0, n, (5000, n))
    count = np.bincount(relevant, minlength=n)
    result: dict = {"ndcg": {}, "exact": {}}
    for case, s in scores.items():
        total = np.bincount(relevant, s["reranked"] - s["hybrid"], minlength=n)
        low, high = np.percentile(total[boot].sum(1) / count[boot].sum(1), [2.5, 97.5])
        result["ndcg"][case] = {m: float(v.mean()) for m, v in s.items()} | {
            "difference, 95% CI": [float(low), float(high)]
        }

    chosen, texts, lookups = plant_lookups(passages["es"])
    vectors = list(docs["es"])
    for i, vec in zip(chosen, embed_texts([texts[i] for i in chosen], model), strict=True):
        vectors[i] = vec
    asked = {kind: (qs, [embed_query(q, model) for q in qs]) for kind, qs in lookups.items()}
    for kind, modes in _search_all(model, texts, vectors, asked).items():
        result["exact"][kind] = {
            mode: {
                "first": float(np.mean([r[:1] == [i] for r, i in zip(rs, chosen, strict=True)])),
                "top5": float(np.mean([i in r[:5] for r, i in zip(rs, chosen, strict=True)])),
            }
            for mode, rs in modes.items()
        }
    return result


def report(results: dict) -> None:
    for model, r in results.items():
        print(f"\n### `{model}`\n\n| NDCG@10 | Hybrid | + mLateOn | Difference |")
        print("|---|---|---|---|")
        for case, v in r["ndcg"].items():
            low, high = v["difference, 95% CI"]
            print(
                f"| {case} | {v['hybrid']:.3f} | {v['reranked']:.3f} "
                f"| {v['reranked'] - v['hybrid']:+.3f} [{low:+.3f}, {high:+.3f}] |"
            )
        print("\n| Found first / in top 5 | Hybrid | + mLateOn |\n|---|---|---|")
        for kind, v in r["exact"].items():
            cells = " | ".join(f"{m['first']:.0%} / {m['top5']:.0%}" for m in v.values())
            print(f"| {kind} | {cells} |")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--models", nargs="+", default=MODELS)
    parser.add_argument("--report", action="store_true", help="only print the saved results")
    args = parser.parse_args()
    results = json.loads(OUT.read_text()) if OUT.exists() else {}
    if not args.report:
        for model in args.models:
            results[model] = run(model)
            OUT.write_text(json.dumps(results, indent=1) + "\n")
    report(results)


if __name__ == "__main__":
    main()
