"""Keyword weight of hybrid search with multilingual models (``vstash/fusion.py``).

Compares three ways of weighing FTS5 against vectors, on vstash's real pipeline:

- ``adaptive``: adaptive RRF, the default for models without a keyword weight;
- ``fixed``: keyword weight always 0.1;
- ``shipped``: 0.1 unless the best keyword hit answers the query's words.

Retrieval set: Belebele (``facebook/belebele``, CC BY-SA 4.0), 488 passages and
900 questions translated by people into every language. Cases:

- ``same``: question and passages in the same language;
- ``cross``: question in one language, passages in another;
- ``mixed``: each passage stored in only one of es/en/fr/de/pt, as in a
  multilingual memory.

The rule's constants were chosen on a third of the questions (and on private
Spanish notes), so scores are given for that third (``dev``) and for the other
two thirds (``held-out``), which played no part in choosing them.

``exact`` measures what a low keyword weight can break: 150 Spanish passages
get an invented code and surname, which are then searched alone and inside a
question.

    python -m experiments.multilingual_fusion [--models ...]
    python -m experiments.multilingual_fusion --report

Per-model results go to ``experiments/results/multilingual_fusion.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import tempfile
from pathlib import Path

import numpy as np

DATASET = "facebook/belebele"
REVISION = "c8e56b6fb6e58e7000e648ffb8828375ac7c059b"
LANGS = {
    "es": "spa_Latn",
    "en": "eng_Latn",
    "fr": "fra_Latn",
    "de": "deu_Latn",
    "pt": "por_Latn",
    "ar": "arb_Arab",
    "ja": "jpn_Jpan",
}
MIXED = ("es", "en", "fr", "de", "pt")
# case -> [(question language, passage language or "mixed")]
CASES = {
    "same": [(lang, lang) for lang in LANGS],
    "cross": [("es", "en"), ("en", "es"), ("fr", "es"), ("es", "de"), ("ja", "en"), ("en", "ar")],
    "mixed": [("es", "mixed"), ("en", "mixed")],
}
MODELS = [
    "jinaai/jina-embeddings-v5-text-nano-retrieval",
    "lightonai/mDenseOn",
    "hotchpotch/bekko-embedding-v1-a25m",
]
WEIGHT = 0.1
MODES = {
    "adaptive": (None, {}),
    "fixed": (None, {"vec_weight": 1 - WEIGHT, "fts_weight": WEIGHT}),
    "shipped": (WEIGHT, {}),
}
N_EXACT = 150
OUT = Path(__file__).parent / "results" / "multilingual_fusion.json"


def _load():
    """``(passages, questions, relevant)``: per-language passages and questions, aligned."""
    from huggingface_hub import hf_hub_download

    rows = {}
    for lang, code in LANGS.items():
        path = hf_hub_download(
            DATASET, f"data/{code}.jsonl", repo_type="dataset", revision=REVISION
        )
        with open(path, encoding="utf-8") as f:
            rows[lang] = {(r["link"], r["question_number"]): r for r in map(json.loads, f)}
    keys = sorted(rows["en"])
    assert all(sorted(r) == keys for r in rows.values()), "languages do not align"
    index: dict[str, int] = {}
    for k in keys:
        index.setdefault(rows["en"][k]["flores_passage"], len(index))
    relevant = [index[rows["en"][k]["flores_passage"]] for k in keys]
    passages, questions = {}, {}
    for lang, r in rows.items():
        by_id = {i: r[k]["flores_passage"] for i, k in zip(relevant, keys, strict=True)}
        passages[lang] = [by_id[i] for i in range(len(index))]
        questions[lang] = [r[k]["question"] for k in keys]
    return passages, questions, relevant


def _search_all(texts, vectors, queries, query_vectors, top_k=10) -> dict[str, list[list[int]]]:
    """Ranked passage numbers per mode."""
    from vstash.store import VstashStore

    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        for mode, (weight, options) in MODES.items():
            with VstashStore(
                f"{tmp}/s.db", embedding_dim=len(vectors[0]), keyword_weight=weight
            ) as store:
                if not out:
                    with store.batch_mode(defer_fts=True):
                        for i, (text, vec) in enumerate(zip(texts, vectors, strict=True)):
                            store.add_document(
                                path=str(i), title=str(i), chunks=[text], embeddings=[vec]
                            )
                out[mode] = [
                    [int(h.path) for h in store.search(v, q, top_k=top_k, **options)]
                    for q, v in zip(queries, query_vectors, strict=True)
                ]
    return out


def _ndcg(ranking: list[int], relevant: int) -> float:
    return 1 / math.log2(ranking.index(relevant) + 2) if relevant in ranking else 0.0


def plant_lookups(passages: list[str]) -> tuple[list[int], list[str], dict[str, list[str]]]:
    """Give ``N_EXACT`` passages an invented code and surname.

    Returns the passages chosen, all the texts, and per kind of lookup one
    query for each chosen passage.
    """
    rng = random.Random(7)
    texts = list(passages)
    chosen = rng.sample(range(len(texts)), N_EXACT)
    queries: dict[str, list[str]] = {
        "code": [],
        "code in question": [],
        "name": [],
        "name in question": [],
    }
    for i in chosen:
        code = "".join(rng.choices("ABCDEFGHKLMNPRTVXZ", k=2)) + f"-{rng.randint(1000, 9999)}"
        name = "".join(rng.choice("bcdfglmnprstvz") + rng.choice("aeiou") for _ in range(4)).title()
        texts[i] += f" Referencia {code}, lo lleva {name}."
        queries["code"].append(code)
        queries["code in question"].append(f"¿Qué decía la nota con la referencia {code}?")
        queries["name"].append(name)
        queries["name in question"].append(f"¿Qué asunto lleva {name}?")
    return chosen, texts, queries


def _exact(model: str, passages: list[str], vectors: list) -> dict:
    """Share of invented codes and surnames found first / in the top 5."""
    from vstash.embed import embed_query, embed_texts

    chosen, texts, queries = plant_lookups(passages)
    vectors = list(vectors)
    for i, vec in zip(chosen, embed_texts([texts[i] for i in chosen], model), strict=True):
        vectors[i] = vec
    out = {}
    for kind, qs in queries.items():
        ranked = _search_all(texts, vectors, qs, [embed_query(q, model) for q in qs])
        out[kind] = {
            mode: {
                "first": float(np.mean([r[:1] == [i] for r, i in zip(rs, chosen, strict=True)])),
                "top5": float(np.mean([i in r[:5] for r, i in zip(rs, chosen, strict=True)])),
            }
            for mode, rs in ranked.items()
        }
    return out


def run(model: str) -> dict:
    from vstash.embed import embed_query, embed_texts

    passages, questions, relevant = _load()
    docs = {lang: embed_texts(p, model) for lang, p in passages.items()}
    asked = {q for pairs in CASES.values() for q, _ in pairs}
    qvecs = {lang: [embed_query(q, model) for q in questions[lang]] for lang in asked}
    n = len(passages["es"])
    passages["mixed"] = [passages[MIXED[i % len(MIXED)]][i] for i in range(n)]
    docs["mixed"] = [docs[MIXED[i % len(MIXED)]][i] for i in range(n)]

    result: dict = {"ndcg": {}, "exact": _exact(model, passages["es"], docs["es"])}
    rng = np.random.default_rng(42)
    # Questions about the same passage are not independent: resample passages.
    boot = rng.integers(0, n, (5000, n))
    for case, pairs in CASES.items():
        scores = {mode: np.zeros(len(relevant)) for mode in MODES}
        for q_lang, d_lang in pairs:
            ranked = _search_all(passages[d_lang], docs[d_lang], questions[q_lang], qvecs[q_lang])
            for mode, rs in ranked.items():
                scores[mode] += [_ndcg(r, i) for r, i in zip(rs, relevant, strict=True)]
        for split in ("dev", "held-out"):
            pick = np.array([(k % 3 == 0) == (split == "dev") for k in range(len(relevant))])
            groups = np.array(relevant)[pick]
            count = np.bincount(groups, minlength=n)
            row = {m: float(s[pick].mean() / len(pairs)) for m, s in scores.items()}
            diff = (scores["shipped"] - scores["adaptive"])[pick] / len(pairs)
            total = np.bincount(groups, diff, minlength=n)
            low, high = np.percentile(total[boot].sum(1) / count[boot].sum(1), [2.5, 97.5])
            row["shipped - adaptive, 95% CI"] = [float(low), float(high)]
            result["ndcg"][f"{case} / {split}"] = row
    return result


def report(results: dict) -> None:
    for model, r in results.items():
        print(
            f"\n### `{model}`\n\n| NDCG@10 | Adaptive | Fixed 0.1 | Shipped | Shipped - adaptive |"
        )
        print("|---|---|---|---|---|")
        for case, v in r["ndcg"].items():
            low, high = v["shipped - adaptive, 95% CI"]
            print(
                f"| {case} | {v['adaptive']:.3f} | {v['fixed']:.3f} | {v['shipped']:.3f} "
                f"| {v['shipped'] - v['adaptive']:+.3f} [{low:+.3f}, {high:+.3f}] |"
            )
        print("\n| Found first / in top 5 | Adaptive | Fixed 0.1 | Shipped |\n|---|---|---|---|")
        for kind, v in r["exact"].items():
            cells = " | ".join(f"{v[m]['first']:.0%} / {v[m]['top5']:.0%}" for m in MODES)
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
