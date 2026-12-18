import json
import tempfile
import unittest
from pathlib import Path

from helpers import DATA, OFFICIAL_RUNS, needs_data, needs_kit, needs_official_runs, slow

from reteco.evaluate import evaluate
from reteco.topics import build_topics, write_topics
from retrievers.bm25 import run


def _read_trec(path, depth=100):
    out = {}
    for line in Path(path).read_text().splitlines():
        qid, _, doc, rank, score, _ = line.split()
        if int(rank) <= depth:
            out.setdefault(qid, {})[doc] = float(score)
    return out


@slow
@needs_data
@needs_kit
@needs_official_runs
class ReproduceOfficialBM25(unittest.TestCase):
    """iota 1a train: same top-100 and same nDCG@10 as the organizers' run."""

    def test_iota_1a_train(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            topics_path = tmp / "1a_train.jsonl"
            write_topics(topics_path, build_topics(DATA, "1a", "train", domains=["iota"]))
            [path] = run(DATA, [topics_path], "bm25", tmp / "runs")

            ours = _read_trec(path)
            official = _read_trec(OFFICIAL_RUNS / "track1_tempo/iota/run_1a_train.trec")
            self.assertEqual(set(ours), set(official))
            for qid, ref in official.items():
                mine = ours[qid]
                for doc in set(mine) & set(ref):
                    self.assertAlmostEqual(mine[doc], ref[doc], delta=1e-6)
                # Top-100 membership may differ only among docs tied at the cut.
                cut = min(ref.values())
                for doc in set(mine) ^ set(ref):
                    score = mine.get(doc, ref.get(doc))
                    self.assertAlmostEqual(score, cut, delta=1e-6, msg=f"{qid}/{doc}")

            result, _ = evaluate(DATA, tmp / "runs" / "bm25", "1a", ["train"], domains=["iota"])
            published = json.loads((OFFICIAL_RUNS / "track1_tempo/iota/results.json").read_text())
            self.assertEqual(round(result["per_domain"]["iota"]["ndcg_cut_10"], 5),
                             published["1a_train"]["NDCG@10"])


if __name__ == "__main__":
    unittest.main()
