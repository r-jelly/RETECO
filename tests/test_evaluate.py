import json
import math
import shutil
import tempfile
import unittest
from pathlib import Path

from helpers import DATA, OFFICIAL_RUNS, import_kit, needs_data, needs_kit, needs_official_runs

from reteco.evaluate import evaluate
from reteco.runio import run_path, write_run


def _fake_domain(root, track, domain, key, split, qrels, docs):
    d = root / track / domain
    d.mkdir(parents=True, exist_ok=True)
    (d / "documents.jsonl").write_text("".join(json.dumps({key: x, "content": ""}) + "\n"
                                               for x in docs))
    (d / f"qrels_{split}.txt").write_text("".join(f"{q}\t0\t{doc}\t1\n"
                                                  for q, ds in qrels.items() for doc in ds))


class Synthetic(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.data = Path(self.tmp.name) / "data"
        self.runs = Path(self.tmp.name) / "runs" / "sys"

    def tearDown(self):
        self.tmp.cleanup()

    def _run(self, domain, split, scores, track="track1_tempo", sub="1a"):
        write_run(run_path(self.runs.parent, "sys", track, domain, sub, split), scores, "sys")

    def test_missing_topic_scores_zero(self):
        _fake_domain(self.data, "track1_tempo", "a", "id", "dev",
                     {"q1": ["d1"], "q2": ["d2"]}, ["d1", "d2", "d3"])
        self._run("a", "dev", {"q1": {"d1": 2.0, "d3": 1.0}})
        result, rows = evaluate(self.data, self.runs, "1a", ["dev"])
        self.assertEqual(result["per_domain"]["a"]["ndcg_cut_10"], 0.5)
        by_q = {r["qid"]: r for r in rows}
        self.assertEqual((by_q["q1"]["ndcg@10"], by_q["q1"]["first_gold_rank"]), (1.0, 1))
        self.assertEqual((by_q["q2"]["ndcg@10"], by_q["q2"]["first_gold_rank"]), (0.0, None))
        self.assertEqual(by_q["q1"]["n_gold"], 1)

    def test_tie_break(self):
        _fake_domain(self.data, "track1_tempo", "a", "id", "dev", {"q": ["a1"]}, ["a1", "b1"])
        self._run("a", "dev", {"q": {"a1": 1.0, "b1": 1.0}})
        _, [row] = evaluate(self.data, self.runs, "1a", ["dev"])
        self.assertEqual(row["first_gold_rank"], 2)  # tie: b1 > a1 by doc id
        self.assertAlmostEqual(row["ndcg@10"], 1 / math.log2(3))

    def test_missing_domain_counts_zero(self):
        for dom in ("a", "b"):
            _fake_domain(self.data, "track1_tempo", dom, "id", "dev", {"q": ["d"]}, ["d"])
        self._run("a", "dev", {"q": {"d": 1.0}})
        result, _ = evaluate(self.data, self.runs, "1a", ["dev"])
        self.assertEqual(result["per_domain"]["b"]["ndcg_cut_10"], 0.0)
        self.assertFalse(result["per_domain"]["b"]["run_present"])
        self.assertEqual(result["macro_ndcg_cut_10"], 0.5)

    def test_same_qid_two_domains(self):
        for dom in ("x", "y"):
            _fake_domain(self.data, "track2_recor", dom, "doc_id", "dev",
                         {"1_turn_2": [f"{dom}1"]}, [f"{dom}1", f"{dom}2"])
        self._run("x", "dev", {"1_turn_2": {"x1": 2.0, "x2": 1.0}}, "track2_recor", "2a")
        self._run("y", "dev", {"1_turn_2": {"y2": 2.0, "y1": 1.0}}, "track2_recor", "2a")
        result, rows = evaluate(self.data, self.runs, "2a", ["dev"])
        self.assertEqual(result["per_domain"]["x"]["ndcg_cut_10"], 1.0)
        self.assertAlmostEqual(result["per_domain"]["y"]["ndcg_cut_10"], 1 / math.log2(3))
        self.assertEqual({r["turn"] for r in rows}, {2})

    def test_pooled_splits(self):
        _fake_domain(self.data, "track1_tempo", "a", "id", "train", {"q1": ["d"]}, ["d"])
        _fake_domain(self.data, "track1_tempo", "a", "id", "dev", {"q2": ["d"]}, ["d"])
        self._run("a", "train", {"q1": {"d": 1.0}})
        self._run("a", "dev", {"q2": {"d": 1.0}})
        result, rows = evaluate(self.data, self.runs, "1a", ["train", "dev"])
        self.assertEqual(result["split"], "train+dev")
        self.assertEqual(result["per_domain"]["a"]["topics"], 2)
        self.assertEqual(len(rows), 2)

    def test_pooled_missing_split_reported(self):
        _fake_domain(self.data, "track1_tempo", "a", "id", "train", {"q1": ["d"]}, ["d"])
        _fake_domain(self.data, "track1_tempo", "a", "id", "dev", {"q2": ["d"]}, ["d"])
        self._run("a", "dev", {"q2": {"d": 1.0}})
        result, _ = evaluate(self.data, self.runs, "1a", ["train", "dev"])
        self.assertEqual(result["per_domain"]["a"]["missing_splits"], ["train"])
        self.assertEqual(result["per_domain"]["a"]["ndcg_cut_10"], 0.5)

    def test_pooled_qid_collision_raises(self):
        _fake_domain(self.data, "track1_tempo", "a", "id", "train", {"q": ["d"]}, ["d"])
        _fake_domain(self.data, "track1_tempo", "a", "id", "dev", {"q": ["d"]}, ["d"])
        self._run("a", "dev", {"q": {"d": 1.0}})
        with self.assertRaises(ValueError):
            evaluate(self.data, self.runs, "1a", ["train", "dev"])


@needs_data
@needs_kit
@needs_official_runs
class ParityWithScoreRuns(unittest.TestCase):
    """The official BM25 train runs score identically under both scorers."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.layout = {}
        for name, track, src, sub in (("1a", "track1_tempo", "run_1a_train.trec", "1a"),
                                      ("1b", "track1_tempo", "run_1b_train.trec", "1b"),
                                      ("2a", "track2_recor", "run_2a_train.trec", "2a"),
                                      ("2a_hist", "track2_recor", "run_2a_hist_train.trec", "2a")):
            root = Path(cls.tmp.name) / name
            for ddir in (OFFICIAL_RUNS / track).iterdir():
                dst = run_path(root, "sys", track, ddir.name, sub, "train")
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(ddir / src, dst)
            cls.layout[name] = (root, sub)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_identical_to_score_runs(self):
        import pytrec_eval
        sr = import_kit("score_runs")
        published = {"1a": 0.1075, "1b": 0.1024, "2a": 0.1837, "2a_hist": 0.4539}
        for name, (root, sub) in self.layout.items():
            ours, _ = evaluate(DATA, root / "sys", sub, ["train"])
            ref = sr.score_release(DATA, root / "sys", sub, "train", None,
                                   pytrec_eval.RelevanceEvaluator)
            for dom, vals in ref["per_domain"].items():
                self.assertEqual(ours["per_domain"][dom]["ndcg_cut_10"], vals["ndcg_cut_10"],
                                 f"{name}/{dom}")
            self.assertEqual(ours["macro_ndcg_cut_10"], ref["macro_ndcg_cut_10"], name)
            self.assertEqual(round(ours["macro_ndcg_cut_10"], 4), published[name], name)


if __name__ == "__main__":
    unittest.main()
