import tempfile
import unittest
from pathlib import Path

from reteco.runio import read_run, run_path, write_run, write_system


def _topic(track, domain, subtrack, split, qid):
    return {"track": track, "domain": domain, "subtrack": subtrack, "split": split,
            "qid": qid, "query": "q", "parts": {}}


class RunIO(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_run_path(self):
        self.assertEqual(run_path(self.root, "bm25", "track1_tempo", "iota", "1a", "dev"),
                         self.root / "bm25" / "track1_tempo" / "iota" / "run_1a_dev.trec")

    def test_roundtrip(self):
        path = self.root / "r.trec"
        scores = {"q1": {"d1": 0.5, "d2": 1.25}, "q2": {"d3": 0.1 + 0.2}}
        write_run(path, scores, "sys")
        lines = path.read_text().splitlines()
        self.assertTrue(all(len(ln.split("\t")) == 6 for ln in lines))
        run, counts = read_run(path, {"q1", "q2"}, {"d1", "d2", "d3"})
        self.assertEqual(run, scores)  # repr keeps every float bit
        self.assertEqual(sum(counts.values()), 0)

    def test_tie_order_and_rank(self):
        path = self.root / "r.trec"
        write_run(path, {"q": {"a": 1.0, "c": 1.0, "b": 2.0}}, "sys")
        rows = [ln.split("\t") for ln in path.read_text().splitlines()]
        self.assertEqual([r[2] for r in rows], ["b", "c", "a"])  # ties: doc id descending
        self.assertEqual([r[3] for r in rows], ["1", "2", "3"])

    def test_depth(self):
        path = self.root / "r.trec"
        write_run(path, {"q": {f"d{i}": float(i) for i in range(5)}}, "sys", depth=2)
        self.assertEqual(len(path.read_text().splitlines()), 2)

    def test_rejects_nan(self):
        with self.assertRaises(ValueError):
            write_run(self.root / "r.trec", {"q": {"d": float("nan")}}, "sys")
        self.assertFalse((self.root / "r.trec").exists())

    def test_same_qid_two_domains(self):
        topics = [_topic("track2_recor", "x", "2a", "dev", "1_turn_1"),
                  _topic("track2_recor", "y", "2a", "dev", "1_turn_1")]
        scores = {("x", "1_turn_1"): {"dx": 1.0}, ("y", "1_turn_1"): {"dy": 1.0}}
        paths = write_system(self.root, "s", topics, scores)
        self.assertEqual(len(paths), 2)
        for dom, doc in (("x", "dx"), ("y", "dy")):
            text = run_path(self.root, "s", "track2_recor", dom, "2a", "dev").read_text()
            self.assertEqual([ln.split("\t")[2] for ln in text.splitlines()], [doc])

    def test_clash_raises(self):
        base = [_topic("track2_recor", "x", "2a", "dev", "1_turn_1")]
        hist = [_topic("track2_recor", "x", "2a", "dev", "1_turn_1")]  # 2a_hist also writes 2a
        scores = {("x", "1_turn_1"): {"d": 1.0}}
        written = set()
        write_system(self.root, "s", base, scores, written=written)
        with self.assertRaises(ValueError):
            write_system(self.root, "s", hist, scores, written=written)

    def test_group_without_scores_keeps_existing_file(self):
        topics = [_topic("track2_recor", "x", "2a", "dev", "1_turn_1"),
                  _topic("track2_recor", "y", "2a", "dev", "1_turn_1")]
        y_path = run_path(self.root, "s", "track2_recor", "y", "2a", "dev")
        write_run(y_path, {"1_turn_1": {"old": 1.0}}, "s")
        before = y_path.read_text()
        paths = write_system(self.root, "s", topics, {("x", "1_turn_1"): {"dx": 1.0}})
        self.assertEqual(paths, [run_path(self.root, "s", "track2_recor", "x", "2a", "dev")])
        self.assertEqual(y_path.read_text(), before)

    def test_whitespace_rejected(self):
        for tag, qid, doc in (("a b", "q", "d"), ("t", "q 1", "d"), ("t", "q", "d\t2")):
            with self.assertRaises(ValueError):
                write_run(self.root / "r.trec", {qid: {doc: 1.0}}, tag)
        self.assertFalse((self.root / "r.trec").exists())

    def test_read_run_rules(self):
        path = self.root / "r.trec"
        path.write_text("q\tQ0\td1\t1\t3.0\tt\n"
                        "q\tQ0\td1\t2\t9.0\tt\n"       # duplicate: first occurrence wins
                        "q\tQ0\tnope\t3\t2.0\tt\n"     # not in corpus
                        "q\tQ0\td2\t4\t1.0\n"          # five columns
                        "other\tQ0\td2\t1\t1.0\tt\n")  # unknown topic
        run, counts = read_run(path, {"q"}, {"d1", "d2"})
        self.assertEqual(run, {"q": {"d1": 3.0}})
        self.assertEqual((counts["duplicate_documents"], counts["unknown_documents"],
                          counts["malformed_lines"], counts["unknown_topics"]), (1, 1, 1, 1))


if __name__ == "__main__":
    unittest.main()
