"""Retrieval quality of vstash's embedding models in several languages.

Runs vstash's real pipeline (hybrid RRF + MMR, default settings) and plain
vector search on NanoBEIR (50 queries per task) translated by LightOn:
``lightonai/nanobeir-multilingual``. The same documents and queries exist in
every language, so rows are comparable across languages.

Tasks: SciFact and NFCorpus. Texts are machine translations, and mDenseOn was
trained by the group that published them (on other datasets, machine-translated
the same way), so read this as a check of language coverage, not a ranking.

    python -m experiments.multilingual_nanobeir --langs es fr --models ...

Per-query scores are merged into ``experiments/results/multilingual_nanobeir.json``;
``--report`` prints the table with paired-bootstrap intervals against BGE-small.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import tempfile
from pathlib import Path

import numpy as np

DATASET = "lightonai/nanobeir-multilingual"
REVISION = "ac22f4cddea7f0068ef7419de0cf5c9be6f69aec"
TASKS = ["NanoSciFact", "NanoNFCorpus"]
LANGS = ["en", "es", "fr", "de", "it", "pt"]
BASE = "BAAI/bge-small-en-v1.5"
MODELS = [
    BASE,
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    "lightonai/mDenseOn",
    "hotchpotch/bekko-embedding-v1-a25m",
]
OUT = Path(__file__).parent / "results" / "multilingual_nanobeir.json"


def _load(task: str, lang: str):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download, list_repo_files

    files = list_repo_files(DATASET, repo_type="dataset", revision=REVISION)

    def table(part: str) -> list[dict]:
        name = next(f for f in files if f.endswith(f"{task}_{part}_{lang}.parquet"))
        path = hf_hub_download(DATASET, name, repo_type="dataset", revision=REVISION)
        return pq.read_table(path).to_pylist()

    corpus = {str(r["_id"]): r["text"] for r in table("corpus")}
    queries = {str(r["_id"]): r["text"] for r in table("queries")}
    qrels: dict[str, set[str]] = {}
    for r in table("qrels"):
        qrels.setdefault(str(r["query-id"]), set()).add(str(r["corpus-id"]))
    return corpus, {q: t for q, t in queries.items() if q in qrels}, qrels


def _ndcg10(ranked: list[str], relevant: set[str]) -> float:
    dcg = sum(1 / math.log2(i + 2) for i, d in enumerate(ranked[:10]) if d in relevant)
    return dcg / sum(1 / math.log2(i + 2) for i in range(min(len(relevant), 10)))


def run(model: str, task: str, lang: str) -> dict:
    from vstash.embed import embed_query, embed_texts, get_embedding_dim
    from vstash.store import VstashStore

    corpus, queries, qrels = _load(task, lang)
    ids = list(corpus)
    vecs = np.asarray(embed_texts([corpus[i] for i in ids], model), dtype=np.float32)
    unit = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
    row: dict = {"model": model, "task": task, "lang": lang, "docs": len(ids)}
    dense, hybrid = [], []
    with (
        tempfile.TemporaryDirectory() as tmp,
        VstashStore(f"{tmp}/n.db", embedding_dim=get_embedding_dim(model)) as store,
    ):
        with store.batch_mode(defer_fts=True):
            for i, vec in zip(ids, vecs.tolist(), strict=True):
                store.add_document(path=i, title=i, chunks=[corpus[i]], embeddings=[vec])
        for qid, text in queries.items():
            q = embed_query(text, model)
            top = np.argsort(-(unit @ np.asarray(q, dtype=np.float32)))[:10]
            dense.append(round(_ndcg10([ids[j] for j in top], qrels[qid]), 4))
            hits = store.search(q, text, top_k=10)
            hybrid.append(round(_ndcg10([h.path for h in hits], qrels[qid]), 4))
    return row | {"dense": dense, "hybrid": hybrid}


def _save(row: dict) -> None:
    """Merge one row under a lock: languages can run in parallel processes."""
    with open(OUT.with_suffix(".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        rows = json.loads(OUT.read_text())["results"] if OUT.exists() else []

        def key(r: dict) -> tuple:
            return r["model"], r["lang"], r["task"]

        rows = sorted([r for r in rows if key(r) != key(row)] + [row], key=key)
        body = ",\n".join("  " + json.dumps(r) for r in rows)
        head = json.dumps({"dataset": DATASET, "revision": REVISION})[:-1]
        OUT.write_text(f'{head}, "metric": "NDCG@10", "results": [\n{body}\n]}}\n')


def report() -> None:
    rows = json.loads(OUT.read_text())["results"]
    rng = np.random.default_rng(42)

    def scores(model: str, lang: str, mode: str) -> np.ndarray | None:
        parts = [r[mode] for r in rows if (r["model"], r["lang"]) == (model, lang)]
        return np.concatenate(parts) if len(parts) == len(TASKS) else None

    for mode in ("hybrid", "dense"):
        print(f"\n{mode} NDCG@10, {' + '.join(TASKS)}")
        for lang in LANGS:
            base = scores(BASE, lang, mode)
            for model in dict.fromkeys(r["model"] for r in rows):
                s = scores(model, lang, mode)
                if s is None:
                    continue
                line = f"  {lang}  {model.split('/')[-1]:40s} {s.mean():.3f}"
                if model != BASE and base is not None:
                    d = s - base
                    boot = d[rng.integers(0, len(d), (5000, len(d)))].mean(1)
                    lo, hi = np.percentile(boot, [2.5, 97.5])
                    line += f"  {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]"
                print(line)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--langs", nargs="+", default=LANGS)
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    if args.report:
        report()
        return
    for lang in args.langs:
        for model in args.models:
            for task in TASKS:
                row = run(model, task, lang)
                _save(row)
                print(lang, task, model, f"{np.mean(row['hybrid']):.3f}", flush=True)


if __name__ == "__main__":
    main()
