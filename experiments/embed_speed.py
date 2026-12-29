"""Speed and memory of vstash's embedding backends, one process per model.

Each model is loaded in a fresh process (memory is not shared between rows) and
timed on the same synthetic Spanish text: a short query, and documents of about
50, 200 and 500 words embedded 32 at a time, as ingestion does. Every model runs
on onnxruntime (CPU) inside its own process: MLX and a running ``vstash serve``
are not used.

    python -m experiments.embed_speed [--models ...]

Results go to ``experiments/results/embed_speed.json``. Run it on an idle machine.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path

MODELS = [
    "BAAI/bge-small-en-v1.5",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    "jinaai/jina-embeddings-v5-text-nano-retrieval",
    "lightonai/mDenseOn",
    "hotchpotch/bekko-embedding-v1-a25m",
]
OUT = Path(__file__).parent / "results" / "embed_speed.json"
DOC_WORDS = (50, 200, 500)
BATCH = 32
WORDS = [
    "la",
    "memoria",
    "guarda",
    "cada",
    "nota",
    "con",
    "su",
    "vector",
    "y",
    "la",
    "búsqueda",
    "combina",
    "las",
    "dos",
    "listas",
    "para",
    "encontrar",
    "lo",
    "que",
    "se",
    "decidió",
    "en",
    "la",
    "reunión",
    "del",
    "jueves",
    "sobre",
    "la",
    "migración",
]


def _text(words: int, offset: int) -> str:
    return " ".join(WORDS[(i + offset) % len(WORDS)] for i in range(words))


def _rss_mb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1e6 if sys.platform == "darwin" else 1e3)


def measure(model: str) -> dict:
    from vstash.embed import embed_query, embed_texts, get_embedding_dim

    t0 = time.perf_counter()
    embed_query("hola", model, backend="onnx")
    row: dict = {"model": model, "dim": get_embedding_dim(model)}
    row["load_s"] = round(time.perf_counter() - t0, 2)

    lat = []
    for i in range(100):
        query = _text(8, i)
        t0 = time.perf_counter()
        embed_query(query, model, backend="onnx")
        lat.append((time.perf_counter() - t0) * 1e3)
    row["query_ms_p50"] = round(statistics.median(lat), 2)
    row["query_ms_p95"] = round(sorted(lat)[94], 2)
    row["peak_mb_querying"] = round(_rss_mb())

    for words in DOC_WORDS:
        docs = [_text(words, i) for i in range(BATCH)]
        runs = []
        for _ in range(3):
            t0 = time.perf_counter()
            embed_texts(docs, model, backend="onnx")
            runs.append((time.perf_counter() - t0) * 1e3 / BATCH)
        row[f"doc_ms_{words}w"] = round(min(runs), 1)
    row["peak_mb_indexing"] = round(_rss_mb())
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--one", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.one:
        print(json.dumps(measure(args.one)))
        return
    rows = []
    # The daemon's own flag: embed in this process, never through `vstash serve`.
    env = {**os.environ, "_VSTASH_IS_DAEMON": "1"}
    for model in args.models:
        done = subprocess.run(
            [sys.executable, "-m", "experiments.embed_speed", "--one", model],
            capture_output=True,
            text=True,
            check=True,
            env=env,
        )
        rows.append(json.loads(done.stdout.splitlines()[-1]))
        print(rows[-1], flush=True)
    payload = {"platform": platform.platform(), "batch": BATCH, "results": rows}
    OUT.write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
