"""Official RETECO BM25 over topics files, written as run files.

Retrieval is OfficialBM25 from RETECO/starter_kit/official_baseline.py (commit
069fd1b), itself the verbatim upstream `retrieval_bm25`: pyserini's Lucene
analyzer, gensim LuceneBM25Model(k1=0.9, b=0.4), top-1000. Each domain's index
is built once and shared by every topics file given.

    JAVA_HOME=/usr/lib/jvm/java-25-openjdk-amd64 \
    JVM_PATH=$JAVA_HOME/lib/server/libjvm.so \
    python -m retrievers.bm25 --data reteco_data --topics topics/1a_dev.jsonl --system bm25
"""
import argparse
import json
import sys
from pathlib import Path

from tqdm import tqdm

from reteco.runio import write_system
from reteco.topics import TRACKS, load_topics

JDK_HELP = """retrievers.bm25 needs a JDK for pyserini's Lucene analyzer ({err}).
  export JAVA_HOME=/path/to/jdk
  export JVM_PATH=$JAVA_HOME/lib/server/libjvm.so"""


class OfficialBM25:
    def __init__(self, documents: list[str], doc_ids: list[str]):
        try:
            from pyserini import analysis
        except Exception as e:  # pyjnius raises a bare Exception when no JDK is found
            sys.exit(JDK_HELP.format(err=e))
        from gensim.corpora import Dictionary
        from gensim.models import LuceneBM25Model
        from gensim.similarities import SparseMatrixSimilarity

        self.analyzer = analysis.Analyzer(analysis.get_lucene_analyzer())
        self.doc_ids = doc_ids
        corpus = [self.analyzer.analyze(x) for x in
                  tqdm(documents, desc="  analyze corpus", unit="doc", leave=False)]
        self.dictionary = Dictionary(corpus)
        self.model = LuceneBM25Model(dictionary=self.dictionary, k1=0.9, b=0.4)
        bm25_corpus = self.model[list(map(self.dictionary.doc2bow, corpus))]
        self.index = SparseMatrixSimilarity(
            bm25_corpus, num_docs=len(corpus), num_terms=len(self.dictionary),
            normalize_queries=False, normalize_documents=False)

    def search(self, queries: list[str], query_ids: list[str],
               depth: int = 1000) -> dict[str, dict[str, float]]:
        all_scores = {}
        for qid, query in tqdm(list(zip(query_ids, queries)), desc="  search",
                               unit="q", leave=False):
            toks = self.analyzer.analyze(query)
            sims = self.index[self.model[self.dictionary.doc2bow(toks)]].tolist()
            pairs = sorted(zip(self.doc_ids, sims), key=lambda x: x[1], reverse=True)[:depth]
            all_scores[str(qid)] = {d: s for d, s in pairs}
        return all_scores


def load_corpus(path: Path, key: str) -> tuple[list[str], list[str]]:
    ids, texts = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                ids.append(d[key])
                texts.append(d["content"])
    return ids, texts


def run(data: Path, topics_paths: list[Path], system: str, out: Path,
        depth: int = 1000) -> list[Path]:
    files = [load_topics(p) for p in topics_paths]
    domains = sorted({(t["track"], t["domain"]) for topics in files for t in topics})
    written, paths = set(), []
    for track, domain in domains:
        ddir = Path(data) / track / domain
        doc_ids, documents = load_corpus(ddir / "documents.jsonl", TRACKS[track])
        print(f"=== {track}/{domain}: indexing {len(documents)} documents", flush=True)
        bm25 = OfficialBM25(documents, doc_ids)
        for topics in files:
            mine = [t for t in topics if (t["track"], t["domain"]) == (track, domain)]
            if not mine:
                continue
            found = bm25.search([t["query"] for t in mine], [t["qid"] for t in mine], depth)
            scores = {(domain, qid): docs for qid, docs in found.items()}
            paths += write_system(out, system, mine, scores, depth, written)
    return paths


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=Path("reteco_data"))
    ap.add_argument("--topics", type=Path, nargs="+", required=True)
    ap.add_argument("--system", required=True)
    ap.add_argument("--out", type=Path, default=Path("runs"))
    ap.add_argument("--depth", type=int, default=1000)
    args = ap.parse_args(argv)
    paths = run(args.data, args.topics, args.system, args.out, args.depth)
    print(f"wrote {len(paths)} run files under {args.out / args.system}")


if __name__ == "__main__":
    main()
