"""Build RETECO topics files: one JSON line per query, with its gold when known.

Query strings follow RETECO/starter_kit/official_baseline.py (commit 069fd1b)
exactly. The one difference from the official loaders: a query without gold is
kept (without a "gold" key) instead of dropped, so the test split works too.

    python -m reteco.topics --data reteco_data --out topics --splits train dev
"""
import argparse
import json
from pathlib import Path

TRACKS = {"track1_tempo": "id", "track2_recor": "doc_id"}  # corpus id key per track
NAMES = {"1a": ("track1_tempo", "1a"), "1b": ("track1_tempo", "1b"),
         "2a": ("track2_recor", "2a"), "2a_hist": ("track2_recor", "2a")}
NO_HISTORY = "No previous conversation."


def corpus_ids(domain_dir: Path, key: str) -> set[str]:
    ids = set()
    with open(domain_dir / "documents.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                ids.add(json.loads(line)[key])
    return ids


def _read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _record(track, domain, subtrack, split, qid, query, parts, gold, corpus):
    rec = {"track": track, "domain": domain, "subtrack": subtrack, "split": split,
           "qid": qid, "query": query, "parts": parts}
    kept = [g for g in dict.fromkeys(gold) if g in corpus]
    if kept:
        rec["gold"] = kept
    return rec


def _topics_1a(ddir, split, corpus):
    return [_record("track1_tempo", ddir.name, "1a", split, r["id"], r["query"],
                    {"query": r["query"]}, r.get("gold_ids", []), corpus)
            for r in _read_jsonl(ddir / f"examples_{split}.jsonl")]


def _topics_1b(ddir, split, corpus):
    out = []
    for r in _read_jsonl(ddir / f"steps_{split}.jsonl"):
        for st in r["steps"]:
            parts = {"base_query": r["query"], "step_instruction": st["step_instruction"],
                     "step": st["step"]}
            out.append(_record("track1_tempo", ddir.name, "1b", split, st["step_id"],
                               f"{r['query']}\n\nStep: {st['step_instruction']}",
                               parts, st.get("gold_ids", []), corpus))
    return out


def _topics_2a(ddir, split, corpus, with_history):
    with open(ddir / f"benchmark_{split}.json", encoding="utf-8") as f:
        convs = json.load(f)
    out = []
    for c in convs:
        for t in c["turns"]:
            hist = t.get("conversation_history", "")
            hist = "" if hist == NO_HISTORY else hist
            query = t["query"]
            if with_history and hist:
                query = f"{query}\n\nConversation History:\n{hist}"
            gold = t.get("gold_doc_ids") or t.get("supporting_doc_ids") or []
            out.append(_record("track2_recor", ddir.name, "2a", split,
                               f"{c['id']}_turn_{t['turn_id']}", query,
                               {"query": t["query"], "history": hist, "turn_id": t["turn_id"]},
                               gold, corpus))
    return out


def build_topics(data: Path, name: str, split: str,
                 domains: list[str] | None = None) -> list[dict]:
    track, _ = NAMES[name]
    root = Path(data) / track
    out = []
    for ddir in sorted(p for p in root.iterdir() if p.is_dir()):
        if domains is not None and ddir.name not in domains:
            continue
        corpus = corpus_ids(ddir, TRACKS[track])
        if name == "1a":
            out += _topics_1a(ddir, split, corpus)
        elif name == "1b":
            out += _topics_1b(ddir, split, corpus)
        else:
            out += _topics_2a(ddir, split, corpus, with_history=(name == "2a_hist"))
    return out


def write_topics(path: Path, topics: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for rec in topics:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def load_topics(path: Path) -> list[dict]:
    return _read_jsonl(Path(path))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=Path("reteco_data"))
    ap.add_argument("--out", type=Path, default=Path("topics"))
    ap.add_argument("--splits", nargs="+", default=["train", "dev"])
    ap.add_argument("--names", nargs="+", choices=sorted(NAMES), default=sorted(NAMES))
    args = ap.parse_args(argv)
    for split in args.splits:
        for name in args.names:
            topics = build_topics(args.data, name, split)
            path = args.out / f"{name}_{split}.jsonl"
            write_topics(path, topics)
            print(f"{path}: {len(topics)} topics")


if __name__ == "__main__":
    main()
