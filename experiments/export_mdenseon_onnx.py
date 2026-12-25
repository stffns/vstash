# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "torch==2.11.0",
#   "transformers==5.6.2",
#   "sentence-transformers==5.4.1",
#   "onnx==1.19.1",
#   "onnxscript==0.7.2",
#   "onnxruntime==1.23.2",
#   "numpy>=2",
# ]
# ///
"""Export ``lightonai/mDenseOn`` to ONNX and check it against the original.

LightOn publishes PyTorch weights only; vstash runs embedding models on
onnxruntime. The export follows LightOn's own ``export_onnx.py`` for the
sibling model mLateOn (dynamo exporter, eager attention, padded trace longer
than the 128-token sliding window).

    uv run experiments/export_mdenseon_onnx.py export
    uv run experiments/export_mdenseon_onnx.py check

By default the files (``onnx/model.onnx``, ``onnx/model.onnx_data``, ``tokenizer.json``) go where the
vstash backend looks for them: ``~/.vstash/models/lightonai--mDenseOn@<revision>``,
or under ``VSTASH_MODELS_DIR`` when that is set. ``export`` puts them there only
after the check passes, so a failed export leaves any earlier one in place.

    inputs : input_ids, attention_mask   int64 [batch, sequence], prefix included
    output : sentence_embedding          float32 [batch, 768], [CLS] pooled, L2-normalized
"""

from __future__ import annotations

import argparse
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np

MODEL_ID = "lightonai/mDenseOn"
REVISION = "a5fdb000f7a21da96c3bddde3a782ef777316df3"
QUERY_PREFIX, DOCUMENT_PREFIX = "query: ", "document: "
MAX_TOKENS = 8192
OPSET, IR_VERSION = 18, 9
FILES = ("onnx/model.onnx_data", "tokenizer.json", "onnx/model.onnx")

TEXTS = [
    "Paris is the capital and most populous city of France.",
    "La reunión con Álvaro se movió al jueves por la migración de la base de datos.",
    "Le Louvre est le musée le plus visité au monde.",
    "Ein HNSW-Index baut einen hierarchischen Graphen für die schnelle Nachbarsuche auf.",
    "Lisboa é a capital de Portugal.",
    "القاهرة هي عاصمة جمهورية مصر العربية.",
    "東京は日本の首都です。",
    "def add(a, b):\n    return a + b",
    "¿Qué decidimos?",
    "The vector store keeps one embedding per chunk and fuses it with keyword search. " * 30,
]
SWEEP_WORDS = (8, 90, 130, 400, 1500, 5000)


def _default_out_dir() -> Path:
    root = os.getenv("VSTASH_MODELS_DIR") or Path.home() / ".vstash" / "models"
    return Path(root) / f"{MODEL_ID.replace('/', '--')}@{REVISION[:12]}"


def _long_text(words: int) -> str:
    base = [
        "La",
        "memoria",
        "guarda",
        "cada",
        "nota",
        "con",
        "su",
        "vector",
        "and",
        "the",
        "search",
        "fuses",
        "both",
        "rankings",
    ]
    return " ".join(base[i % len(base)] for i in range(words))


def _reference(source: str, attn: str | None = None):
    from sentence_transformers import SentenceTransformer

    kwargs = {"model_kwargs": {"attn_implementation": attn}} if attn else {}
    revision = None if Path(source).exists() else REVISION
    return SentenceTransformer(source, revision=revision, device="cpu", **kwargs)


def export(source: str, out_dir: Path) -> None:
    import onnx
    import torch
    from huggingface_hub import hf_hub_download

    class Encoder(torch.nn.Module):
        def __init__(self, transformer) -> None:
            super().__init__()
            self.transformer = transformer

        def forward(self, input_ids, attention_mask):
            hidden = self.transformer(
                input_ids=input_ids, attention_mask=attention_mask
            ).last_hidden_state
            return torch.nn.functional.normalize(hidden[:, 0], p=2, dim=-1)

    st = _reference(source, attn="eager")
    batch = st.tokenizer(
        [DOCUMENT_PREFIX + _long_text(300), "query: corta"], padding=True, return_tensors="pt"
    )
    path = out_dir / "onnx" / "model.onnx"
    path.parent.mkdir(parents=True, exist_ok=True)
    axes = {0: "batch_size", 1: "sequence_length"}
    with torch.no_grad():
        torch.onnx.export(
            Encoder(st[0].auto_model).eval(),
            (batch["input_ids"], batch["attention_mask"]),
            str(path),
            input_names=["input_ids", "attention_mask"],
            output_names=["sentence_embedding"],
            dynamic_shapes=(axes, axes),
            opset_version=OPSET,
            dynamo=True,
            external_data=False,
            optimize=True,
        )
    # Drop the exporter's stack traces (they hold local paths) and lower the IR
    # version so older onnxruntime releases can load the file.
    model = onnx.load(str(path))
    for node in model.graph.node:
        del node.metadata_props[:]
    del model.graph.metadata_props[:]
    model.ir_version = IR_VERSION
    # Weights in a separate file are memory-mapped by onnxruntime; in a single
    # file the process peaks at about 3 GB instead.
    weights = path.with_name("model.onnx_data")
    weights.unlink(missing_ok=True)
    path.unlink()
    onnx.save(model, str(path), save_as_external_data=True, location=weights.name)
    onnx.checker.check_model(str(path), full_check=True)

    local = Path(source) / "tokenizer.json"
    tok = (
        local if local.exists() else hf_hub_download(MODEL_ID, "tokenizer.json", revision=REVISION)
    )
    shutil.copyfile(tok, out_dir / "tokenizer.json")
    print(f"saved {path} + {weights.name} ({weights.stat().st_size / 1e6:.0f} MB)")


def check(source: str, out_dir: Path, tol: float) -> None:
    import onnxruntime as ort
    from tokenizers import Tokenizer

    st = _reference(source)
    session = ort.InferenceSession(
        str(out_dir / "onnx" / "model.onnx"), providers=["CPUExecutionProvider"]
    )
    tokenizer = Tokenizer.from_file(str(out_dir / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=MAX_TOKENS)

    def run(texts: list[str], pad: bool) -> np.ndarray:
        encs = tokenizer.encode_batch(texts)
        rows = [encs] if pad else [[e] for e in encs]
        out = []
        for group in rows:
            width = max(len(e.ids) for e in group)
            ids = np.zeros((len(group), width), dtype=np.int64)
            mask = np.zeros_like(ids)
            for r, e in enumerate(group):
                n = sum(e.attention_mask)
                ids[r, :n], mask[r, :n] = e.ids[:n], 1
            out.append(session.run(None, {"input_ids": ids, "attention_mask": mask})[0])
        return np.concatenate(out)

    tokenizer.no_padding()
    failed = False
    for name, prefix in (("query", QUERY_PREFIX), ("document", DOCUMENT_PREFIX)):
        prefixed = [prefix + t for t in TEXTS]
        same = all(tokenizer.encode(p).ids == st.tokenizer(p)["input_ids"] for p in prefixed)
        ref = st.encode(TEXTS, prompt_name=name, normalize_embeddings=True, batch_size=1)
        for pad in (False, True):
            cos = (ref * run(prefixed, pad)).sum(1)
            ok = same and bool((1 - cos).max() < tol)
            failed |= not ok
            print(
                f"{name:8s} padded={pad!s:5s} same_tokens={same} min cosine={cos.min():.7f} {'ok' if ok else 'FAIL'}"
            )
    for words in SWEEP_WORDS:
        text = _long_text(words)
        ref = st.encode([text], prompt_name="document", normalize_embeddings=True)
        cos = float((ref * run([DOCUMENT_PREFIX + text], False)).sum())
        ok = 1 - cos < tol
        failed |= not ok
        n = len(tokenizer.encode(DOCUMENT_PREFIX + text).ids)
        print(f"length   tokens={n:5d} cosine={cos:.7f} {'ok' if ok else 'FAIL'}")
    if failed:
        raise SystemExit("ONNX and PyTorch vectors differ")


def export_checked(source: str, out_dir: Path, tol: float) -> None:
    """Export and check in a staging directory; publish the files only if they pass."""
    out_dir.mkdir(parents=True, exist_ok=True)
    # Inside out_dir: same filesystem, so each os.replace is atomic.
    with tempfile.TemporaryDirectory(prefix=".export-", dir=out_dir) as tmp:
        staging = Path(tmp)
        export(source, staging)
        check(source, staging, tol)
        (out_dir / "onnx").mkdir(exist_ok=True)
        for name in FILES:
            os.replace(staging / name, out_dir / name)
    print(f"published to {out_dir}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("command", choices=["export", "check"])
    p.add_argument("--out-dir", type=Path, default=_default_out_dir())
    p.add_argument("--source", default=MODEL_ID, help="Hub id (pinned revision) or local copy")
    p.add_argument("--tol", type=float, default=1e-5, help="max 1 - cosine")
    a = p.parse_args()
    if a.command == "export":
        export_checked(a.source, a.out_dir, a.tol)
    else:
        check(a.source, a.out_dir, a.tol)


if __name__ == "__main__":
    main()
