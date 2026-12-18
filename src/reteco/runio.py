"""Read and write TREC run files in the official RETECO layout.

    runs/<system>/<track>/<domain>/run_<subtrack>_<split>.trec
    qid<TAB>Q0<TAB>docid<TAB>rank<TAB>score<TAB>tag

Written order is the order the scorer uses (score descending, ties by document
id descending), so the rank column agrees with scoring. Scores are written with
repr() so rereading a file never creates new ties.
"""
import math
import os
import tempfile
from pathlib import Path


def run_path(root: Path, system: str, track: str, domain: str, subtrack: str,
             split: str) -> Path:
    return Path(root) / system / track / domain / f"run_{subtrack}_{split}.trec"


def ranked(docs: dict[str, float]) -> list[tuple[str, float]]:
    order = sorted(docs.items(), key=lambda x: x[0], reverse=True)
    order.sort(key=lambda x: -x[1])  # stable: ties keep doc id descending
    return order


def _has_space(text: str) -> bool:
    return any(c.isspace() for c in text)


def write_run(path: Path, scores: dict[str, dict[str, float]], tag: str,
              depth: int = 1000) -> None:
    lines = []
    if _has_space(tag):
        raise ValueError(f"run tag must not contain whitespace: {tag!r}")
    for qid, docs in scores.items():
        for rank, (doc, score) in enumerate(ranked(docs)[:depth], 1):
            if _has_space(qid) or _has_space(doc):  # the scorer splits on whitespace
                raise ValueError(f"whitespace in topic or document id: {qid!r} / {doc!r}")
            score = float(score)
            if not math.isfinite(score):
                raise ValueError(f"non-finite score for {qid}/{doc}: {score}")
            lines.append(f"{qid}\tQ0\t{doc}\t{rank}\t{score!r}\t{tag}\n")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".run-", dir=path.parent, text=True)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.writelines(lines)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def write_system(root: Path, system: str, topics: list[dict],
                 scores: dict[tuple[str, str], dict[str, float]], depth: int = 1000,
                 written: set[Path] | None = None) -> list[Path]:
    """Write one run file per (track, domain, subtrack, split) of `topics`.

    `scores` is keyed by (domain, qid): Track 2 qids repeat across domains.
    A path already in `written` raises instead of being overwritten. A group
    with no scores writes nothing, so an existing file for it is kept.
    """
    written = set() if written is None else written
    groups: dict[Path, dict[str, dict[str, float]]] = {}
    for t in topics:
        docs = scores.get((t["domain"], t["qid"]))
        if docs:
            path = run_path(root, system, t["track"], t["domain"], t["subtrack"], t["split"])
            groups.setdefault(path, {})[t["qid"]] = docs
    clash = sorted(str(p) for p in groups if p in written)
    if clash:
        raise ValueError(f"run file(s) already written in this run: {', '.join(clash)}")
    for path, group in groups.items():
        write_run(path, group, system, depth)
        written.add(path)
    return list(groups)


# Leaderboard run-handling rules, copied from RETECO/starter_kit/score_runs.py
# (commit 069fd1b) :: read_run.
COUNT_KEYS = ("malformed_lines", "unknown_topics", "duplicate_documents",
              "unknown_documents", "duplicate_ranks", "rank_score_disagreements")


def read_run(path: Path, topics, corpus: set[str]):
    run, seen, ranked = {}, {}, {}
    counts = dict.fromkeys(COUNT_KEYS, 0)
    with Path(path).open(encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) != 6:
                counts["malformed_lines"] += 1
                continue
            qid, _, docid, rank, score, _ = parts
            try:
                score = float(score)
                if not math.isfinite(score):
                    raise ValueError
            except ValueError:
                counts["malformed_lines"] += 1
                continue
            if qid not in topics:
                counts["unknown_topics"] += 1
                continue
            try:
                ranked.setdefault(qid, []).append((int(rank), score))
            except ValueError:
                pass
            docs = seen.setdefault(qid, set())
            if docid in docs:
                counts["duplicate_documents"] += 1
                continue
            docs.add(docid)
            if docid not in corpus:
                counts["unknown_documents"] += 1
                continue
            run.setdefault(qid, {})[docid] = score
    for entries in ranked.values():
        counts["duplicate_ranks"] += len(entries) - len({r for r, _ in entries})
        entries.sort()
        counts["rank_score_disagreements"] += sum(
            1 for (_, a), (_, b) in zip(entries, entries[1:]) if b > a)
    return run, counts
