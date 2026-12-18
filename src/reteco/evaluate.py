"""Score a system's runs with the RETECO leaderboard rules, plus per-query scores.

Rules are those of RETECO/starter_kit/score_runs.py (commit 069fd1b):
pytrec_eval nDCG@10 per topic, every qrels topic counts (missing = 0), domains
weighted equally. Several splits can be pooled per domain (e.g. train + dev,
to compare with a paper's full-set numbers).

    python -m reteco.evaluate --data reteco_data --runs runs/bm25 --subtrack 1a --split dev
"""
import argparse
import json
from pathlib import Path

from reteco.runio import COUNT_KEYS, ranked, read_run, run_path

SUBTRACKS = {"1a": ("track1_tempo", "id", "qrels"),
             "1b": ("track1_tempo", "id", "qrels_steps"),
             "2a": ("track2_recor", "doc_id", "qrels")}

SCORING_POLICY = {
    "ranking": "score descending, ties by document id descending "
               "(pytrec_eval / trec_eval); the rank column is not used",
    "topic_universe": "topics present in each domain's qrels",
    "domain_universe": "selected domains, or all domain directories in the release",
    "missing_topics_and_domains": "zero",
    "duplicate_documents": "keep the first occurrence in the file",
    "unknown_documents_and_topics": "discard",
    "malformed_lines": "skip (not six columns, or a score that is not a finite number)",
}


# Copied from score_runs.py :: read_qrels / read_corpus_ids.
def read_qrels(path: Path) -> dict[str, dict[str, int]]:
    qrels = {}
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) != 4:
                raise ValueError(f"{path}:{line_no}: expected four qrels columns")
            qid, _, docid, grade = parts
            try:
                grade = int(grade)
            except ValueError:
                raise ValueError(f"{path}:{line_no}: invalid relevance grade") from None
            if grade < 0:
                raise ValueError(f"{path}:{line_no}: negative relevance grade")
            docs = qrels.setdefault(qid, {})
            if docid in docs and docs[docid] != grade:
                raise ValueError(f"{path}:{line_no}: conflicting qrels for {qid}/{docid}")
            docs[docid] = grade
    if not qrels:
        raise ValueError(f"{path}: no judged topics")
    return qrels


def read_corpus_ids(path: Path, key: str) -> set[str]:
    ids = set()
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                docid = json.loads(line)[key]
            except (ValueError, KeyError, TypeError) as e:
                raise ValueError(f"{path}:{line_no}: invalid corpus record: {e}") from e
            if not isinstance(docid, str):
                raise ValueError(f"{path}:{line_no}: document ID must be a string")
            ids.add(docid)
    return ids


def _step_periods(path: Path) -> dict[str, list[set[str]]]:
    """1a query id -> one gold set per step (scorer.py :: load_steps)."""
    periods = {}
    if path.is_file():
        with path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    periods[rec["id"]] = [set(st.get("gold_ids", [])) for st in rec.get("steps", [])]
    return periods


def _query_row(domain, qid, gold, docs, score, subtrack, periods):
    order = [d for d, _ in ranked(docs)]
    relevant = {d for d, g in gold.items() if g > 0}
    first = next((i for i, d in enumerate(order, 1) if d in relevant), None)
    row = {"domain": domain, "qid": qid, "ndcg@10": score.get("ndcg_cut_10", 0.0),
           "recall@100": score.get("recall_100", 0.0), "n_gold": len(relevant),
           "first_gold_rank": first}
    if subtrack == "1a":
        top = set(order[:10])  # ir_metrics.temporal_coverage_at_k
        steps = periods.get(qid)
        row["tc@10"] = sum(1 for g in steps if top & g) / len(steps) if steps else None
    elif subtrack == "2a":
        row["turn"] = int(qid.rsplit("_turn_", 1)[1])
    return row


def evaluate(data: Path, system_dir: Path, subtrack: str, splits: list[str],
             domains: list[str] | None = None) -> tuple[dict, list[dict]]:
    import pytrec_eval

    track, key, qrels_name = SUBTRACKS[subtrack]
    data, system_dir = Path(data), Path(system_dir)
    root = data / track
    if not root.is_dir():
        raise ValueError(f"release directory not found: {root}")
    available = sorted(p.name for p in root.iterdir() if p.is_dir())
    selected = sorted(domains) if domains else available
    if len(selected) != len(set(selected)) or any(d not in available for d in selected):
        raise ValueError("domains must be unique and exist in the release")
    run_root = system_dir / track
    unexpected = sorted(p.name for p in run_root.iterdir()
                        if p.is_dir() and p.name not in available) if run_root.is_dir() else []
    if unexpected:
        raise ValueError(f"unknown run domains: {', '.join(unexpected)}")

    result = {"subtrack": subtrack, "split": "+".join(splits), "partial_domains": bool(domains),
              "scoring_policy": SCORING_POLICY, "per_domain": {}}
    rows, found_run = [], False
    for domain in selected:
        folder = root / domain
        corpus = read_corpus_ids(folder / "documents.jsonl", key)
        qrels, run, periods = {}, {}, {}
        counts, present, missing = dict.fromkeys(COUNT_KEYS, 0), False, []
        for split in splits:
            split_qrels = read_qrels(folder / f"{qrels_name}_{split}.txt")
            clash = set(split_qrels) & set(qrels)
            if clash:
                raise ValueError(f"{domain}: topic ids repeat across splits, e.g. {min(clash)}")
            qrels.update(split_qrels)
            if subtrack == "1a":
                periods.update(_step_periods(folder / f"steps_{split}.jsonl"))
            path = run_path(system_dir.parent, system_dir.name, track, domain, subtrack, split)
            if path.is_file():
                present = found_run = True
                split_run, split_counts = read_run(path, split_qrels, corpus)
                run.update(split_run)
                for k in COUNT_KEYS:
                    counts[k] += split_counts[k]
            else:
                missing.append(split)
        evaluator = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut.10", "recall.100"})
        scores = evaluator.evaluate(run) if run else {}
        # Same expression as score_runs.score_domain, so the floats match exactly.
        ndcg = sum(scores.get(qid, {}).get("ndcg_cut_10", 0.0) for qid in qrels) / len(qrels)
        result["per_domain"][domain] = {"ndcg_cut_10": ndcg, "topics": len(qrels),
                                        "topics_with_results": len(run),
                                        "run_present": present, "missing_splits": missing,
                                        **counts}
        rows += [_query_row(domain, qid, gold, run.get(qid, {}), scores.get(qid, {}),
                            subtrack, periods) for qid, gold in qrels.items()]
    if not found_run:
        raise ValueError("no run files found for the selected sub-track, splits and domains")
    result["macro_ndcg_cut_10"] = sum(
        d["ndcg_cut_10"] for d in result["per_domain"].values()) / len(selected)
    return result, rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=Path("reteco_data"))
    ap.add_argument("--runs", type=Path, required=True, help="system directory, e.g. runs/bm25")
    ap.add_argument("--subtrack", required=True, choices=sorted(SUBTRACKS))
    ap.add_argument("--split", nargs="+", required=True)
    ap.add_argument("--domains", nargs="+")
    args = ap.parse_args(argv)
    try:
        result, rows = evaluate(args.data, args.runs, args.subtrack, args.split, args.domains)
    except (OSError, ValueError) as e:
        ap.exit(2, f"error: {e}\n")
    tag = f"{args.subtrack}_{result['split']}"
    with open(args.runs / f"eval_{tag}.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    with open(args.runs / f"perquery_{tag}.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    for domain, d in result["per_domain"].items():
        missing = f"  (no run file: {', '.join(d['missing_splits'])})" if d["missing_splits"] else ""
        print(f"  {domain:<20} nDCG@10 {d['ndcg_cut_10']:.4f}  ({d['topics']} topics){missing}")
    partial = " (partial domains)" if result["partial_domains"] else ""
    print(f"{args.runs.name} {tag}: macro nDCG@10 {result['macro_ndcg_cut_10']:.4f}{partial}")
    print(f"wrote {args.runs / f'eval_{tag}.json'} and perquery_{tag}.jsonl")


if __name__ == "__main__":
    main()
