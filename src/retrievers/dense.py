"""Dense retrieval over topics files: one registry row per embedding model.

Model settings are copied from Tempo's retrievers.py (github.com/tempo-bench/Tempo,
commit 8731487); each row names the function it came from. Document embeddings
are cached per model, track and domain, and rebuilt when the corpus file or the
model settings change.

    python -m retrievers.dense --model bge --topics topics/2a_dev.jsonl --system bge
"""
import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from reteco.runio import write_system
from reteco.topics import TRACKS, load_topics
from retrievers.bm25 import load_corpus

TEMPO_QUERY_INST = "Represent this query for retrieving relevant documents: "

MODELS = {
    # Tempo used SentenceTransformer (fp32, CLS pooling, normalized, 512 tokens).
    # shortcut: fp16 for speed; rerun with "float32" if a check misses the paper.
    "bge": {"hf": "BAAI/bge-large-en-v1.5", "pooling": "cls", "normalize": True,
            "query_inst": TEMPO_QUERY_INST, "doc_inst": "", "max_len_q": 512, "max_len_d": 512,
            "dtype": "float16", "source": "Tempo retrievers.py@8731487 retrieval_sbert_bge"},
}
QUERY_ONLY = ("query_inst", "max_len_q")  # settings that never touch document vectors


def weights_fingerprint(hf: str) -> str | None:
    """Identify the weights behind `hf`: a local folder's file stats, or the
    cached hub snapshot (commit) id. None when neither can be found."""
    local = Path(hf)
    if local.is_dir():
        files = sorted(p for p in local.iterdir()
                       if p.name == "config.json" or p.suffix in (".safetensors", ".bin"))
        stats = [(p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in files]
        return hashlib.sha256(json.dumps(stats).encode()).hexdigest()
    from huggingface_hub import try_to_load_from_cache
    cached = try_to_load_from_cache(hf, "config.json")
    return Path(cached).parent.name if isinstance(cached, str) else None


def pool(hidden: torch.Tensor, mask: torch.Tensor, how: str) -> torch.Tensor:
    """Pool token states (right-padded batch) into one vector per text."""
    if how == "cls":
        return hidden[:, 0]
    if how == "mean":
        m = mask.unsqueeze(-1).to(hidden.dtype)
        return (hidden * m).sum(1) / m.sum(1)
    if how == "last":
        return hidden[torch.arange(hidden.shape[0]), mask.sum(1) - 1]
    raise ValueError(f"unknown pooling: {how}")


class Encoder:
    def __init__(self, cfg: dict, device: str | None = None):
        from transformers import AutoModel, AutoTokenizer
        self.cfg = cfg
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(cfg["hf"])
        self.tok.padding_side = "right"  # pool() assumes right padding
        self.model = AutoModel.from_pretrained(cfg["hf"], dtype=getattr(torch, cfg["dtype"]))
        self.model.to(self.device).eval()
        self.weights = weights_fingerprint(cfg["hf"])  # after loading: the hub snapshot exists

    @torch.inference_mode()
    def encode(self, texts: list[str], batch_size: int, max_len: int) -> np.ndarray:
        order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))  # less padding
        chunks = []
        for start in tqdm(range(0, len(order), batch_size), desc="  encode", unit="batch",
                          leave=False):
            batch = self.tok([texts[i] for i in order[start:start + batch_size]], padding=True,
                             truncation=True, max_length=max_len,
                             return_tensors="pt").to(self.device)
            emb = pool(self.model(**batch).last_hidden_state, batch["attention_mask"],
                       self.cfg["pooling"]).float()
            if self.cfg["normalize"]:
                emb = torch.nn.functional.normalize(emb, dim=-1)
            chunks.append(emb.cpu().numpy())
        out = np.empty((len(texts), chunks[0].shape[1]), dtype=np.float32)
        out[order] = np.concatenate(chunks)
        return out


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def doc_embeddings(encode, cfg: dict, name: str, track: str, domain: str, doc_ids: list[str],
                   texts: list[str], corpus_path: Path, cache: Path) -> np.ndarray:
    base = Path(cache) / "emb" / name / track / domain
    npy, meta_path = Path(f"{base}.npy"), Path(f"{base}.json")
    doc_cfg = {k: v for k, v in cfg.items() if k not in QUERY_ONLY}
    meta = {"doc_ids": doc_ids, "corpus_sha256": _sha256(corpus_path), "cfg": doc_cfg}
    if npy.is_file() and _read_meta(meta_path) == meta:
        return np.load(npy)
    emb = encode([cfg["doc_inst"] + t for t in texts])
    base.parent.mkdir(parents=True, exist_ok=True)
    meta_path.unlink(missing_ok=True)  # the old meta must never vouch for new vectors
    _replace(npy, lambda tmp: np.save(tmp, emb))
    _replace(meta_path, lambda tmp: Path(tmp).write_text(json.dumps(meta)))  # last
    return emb


def _read_meta(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):  # missing or half-written: rebuild
        return None


def _replace(path: Path, write) -> None:
    """Write through a unique temp file, then swap it in (safe across processes)."""
    fd, tmp = tempfile.mkstemp(prefix=f".{path.stem}-", suffix=path.suffix, dir=path.parent)
    os.close(fd)
    try:
        write(tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def top_k(q: np.ndarray, d: np.ndarray, doc_ids: list[str], k: int) -> list[dict[str, float]]:
    out = []
    k = min(k, d.shape[0])
    for start in range(0, len(q), 256):
        sims = q[start:start + 256] @ d.T
        cand = np.argpartition(-sims, k - 1, axis=1)[:, :k]
        for row, idx in zip(sims, cand):
            idx = idx[np.argsort(-row[idx], kind="stable")]
            out.append({doc_ids[j]: float(row[j]) for j in idx})
    return out


def run(data: Path, topics_paths: list[Path], model: str, system: str, out: Path,
        cache: Path, depth: int = 1000, batch_size: int = 64) -> list[Path]:
    cfg = MODELS[model]
    files = [load_topics(p) for p in topics_paths]
    domains = sorted({(t["track"], t["domain"]) for topics in files for t in topics})
    encoder = Encoder(cfg)
    cache_cfg = {**cfg, "weights": encoder.weights}  # retrained weights -> new doc vectors

    def encode_docs(texts):
        return encoder.encode(texts, batch_size, cfg["max_len_d"])

    written, paths = set(), []
    for track, domain in domains:
        corpus_path = Path(data) / track / domain / "documents.jsonl"
        doc_ids, texts = load_corpus(corpus_path, TRACKS[track])
        print(f"=== {track}/{domain}: {len(doc_ids)} documents", flush=True)
        d = doc_embeddings(encode_docs, cache_cfg, model, track, domain, doc_ids, texts,
                           corpus_path, cache)
        for topics in files:
            mine = [t for t in topics if (t["track"], t["domain"]) == (track, domain)]
            if not mine:
                continue
            inst = cfg["query_inst"].format(task=domain)  # Tempo formats with task=domain
            q = encoder.encode([inst + t["query"] for t in mine], batch_size, cfg["max_len_q"])
            found = top_k(q, d, doc_ids, depth)
            scores = {(domain, t["qid"]): f for t, f in zip(mine, found)}
            paths += write_system(out, system, mine, scores, depth, written)
    return paths


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--data", type=Path, default=Path("reteco_data"))
    ap.add_argument("--topics", type=Path, nargs="+", required=True)
    ap.add_argument("--system", help="run directory name (default: the model name)")
    ap.add_argument("--out", type=Path, default=Path("runs"))
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--depth", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args(argv)
    paths = run(args.data, args.topics, args.model, args.system or args.model, args.out,
                args.cache, args.depth, args.batch_size)
    print(f"wrote {len(paths)} run files under {args.out / (args.system or args.model)}")


if __name__ == "__main__":
    main()
