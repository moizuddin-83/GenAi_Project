"""Indexing: embed every chunk and store the vectors in a FAISS index.

IndexFlatIP = exact inner-product search; with L2-normalised vectors this is cosine similarity.
(~5k chunks x 384 dims is tiny, so exact search is both fast and reproducible.)

Run:  python phase2_rag/index.py --chunks $RC_DATA_DIR/processed/chunks_w200.jsonl --name w200
Output: outputs/phase2/index_<name>/{index.faiss, chunks.jsonl, meta.json}
"""
import argparse
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import faiss  # noqa: E402

from common.io import read_jsonl, save_json  # noqa: E402
from common.paths import OUT_DIR, ensure  # noqa: E402
from phase2_rag.chunker import chunk_index_text  # noqa: E402
from phase2_rag.embedder import Embedder  # noqa: E402


def index_dir(name: str) -> Path:
    return OUT_DIR / "phase2" / f"index_{name}"


def build_index(chunks_path, name, model_name="BAAI/bge-small-en-v1.5"):
    out = ensure(index_dir(name))
    chunks = read_jsonl(chunks_path)
    t0 = time.time()
    emb = Embedder(model_name)
    vecs = emb.encode([chunk_index_text(c) for c in chunks], batch_size=64)
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    faiss.write_index(index, str(out / "index.faiss"))
    shutil.copy(chunks_path, out / "chunks.jsonl")
    meta = {"name": name, "embedding_model": model_name, "pooling": emb.pooling, "dim": int(vecs.shape[1]),
            "n_chunks": len(chunks), "chunks_source": str(chunks_path), "seconds": round(time.time() - t0, 1)}
    save_json(out / "meta.json", meta)
    print(f"[index] {name}: {len(chunks)} chunks, dim {vecs.shape[1]}, {meta['seconds']}s -> {out}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    args = ap.parse_args()
    build_index(args.chunks, args.name, args.model)
