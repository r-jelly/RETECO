import json
import tempfile
import unittest
from pathlib import Path

from helpers import DATA, import_kit, needs_data, needs_kit

from reteco.topics import build_topics, load_topics, write_topics


def _jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def make_fake_release(root: Path, split: str, with_gold: bool = True) -> None:
    """One domain per track, enough to exercise every query rule."""
    t1 = root / "track1_tempo" / "dom"
    t1.mkdir(parents=True)
    _jsonl(t1 / "documents.jsonl", [{"id": "d1", "content": "x"}, {"id": "d2", "content": "y"}])
    ex = {"id": "q1", "query": "Q one"}
    step = {"step_id": "q1_step2", "step": 2, "step_instruction": "do it"}
    if with_gold:
        ex["gold_ids"] = ["d1", "missing"]
        step["gold_ids"] = ["d2"]
    _jsonl(t1 / f"examples_{split}.jsonl", [ex])
    _jsonl(t1 / f"steps_{split}.jsonl", [{"id": "q1", "query": "Q one", "steps": [step]}])

    t2 = root / "track2_recor" / "dom"
    t2.mkdir(parents=True)
    _jsonl(t2 / "documents.jsonl", [{"doc_id": "p1", "content": "x"}])
    turns = [{"turn_id": 1, "query": "first?", "conversation_history": "No previous conversation."},
             {"turn_id": 2, "query": "second?", "conversation_history": "Q: first?\nA: yes"}]
    if with_gold:
        turns[0]["gold_doc_ids"] = ["p1"]
        turns[1]["supporting_doc_ids"] = ["p1"]
    (t2 / f"benchmark_{split}.json").write_text(json.dumps([{"id": "7", "turns": turns}]),
                                                encoding="utf-8")


class SyntheticTopics(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        make_fake_release(self.root, "x")

    def tearDown(self):
        self.tmp.cleanup()

    def test_1a_record(self):
        [r] = build_topics(self.root, "1a", "x")
        self.assertEqual(r["query"], "Q one")
        self.assertEqual(r["parts"], {"query": "Q one"})
        self.assertEqual(r["gold"], ["d1"])  # "missing" is not in the corpus
        self.assertEqual((r["track"], r["domain"], r["subtrack"], r["split"], r["qid"]),
                         ("track1_tempo", "dom", "1a", "x", "q1"))

    def test_1b_query_and_parts(self):
        [r] = build_topics(self.root, "1b", "x")
        self.assertEqual(r["query"], "Q one\n\nStep: do it")
        self.assertEqual(r["parts"], {"base_query": "Q one", "step_instruction": "do it", "step": 2})
        self.assertEqual(r["qid"], "q1_step2")
        self.assertEqual(r["gold"], ["d2"])

    def test_2a_and_2a_hist(self):
        base = build_topics(self.root, "2a", "x")
        hist = build_topics(self.root, "2a_hist", "x")
        self.assertEqual([r["qid"] for r in base], ["7_turn_1", "7_turn_2"])
        self.assertEqual([r["subtrack"] for r in base + hist], ["2a"] * 4)
        self.assertEqual(base[1]["query"], "second?")
        self.assertEqual(hist[0]["query"], base[0]["query"])
        self.assertEqual(hist[0]["parts"]["history"], "")
        self.assertEqual(hist[1]["query"], "second?\n\nConversation History:\nQ: first?\nA: yes")
        self.assertEqual(hist[1]["parts"], {"query": "second?", "history": "Q: first?\nA: yes",
                                            "turn_id": 2})
        self.assertEqual(base[1]["gold"], ["p1"])  # supporting_doc_ids fallback

    def test_roundtrip(self):
        topics = build_topics(self.root, "1b", "x")
        path = self.root / "t.jsonl"
        write_topics(path, topics)
        self.assertEqual(load_topics(path), topics)


class NoGoldSplit(unittest.TestCase):
    def test_no_gold_split_kept(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_fake_release(root, "test", with_gold=False)
            for name, n in (("1a", 1), ("1b", 1), ("2a", 2), ("2a_hist", 2)):
                topics = build_topics(root, name, "test")
                self.assertEqual(len(topics), n, name)
                self.assertTrue(all("gold" not in r for r in topics), name)


@needs_data
class RealData(unittest.TestCase):
    @needs_kit
    def test_parity_with_official(self):
        ob = import_kit("official_baseline")
        loaders = {"1a": (ob.topics_1a, "track1_tempo", "id"),
                   "1b": (ob.topics_1b, "track1_tempo", "id"),
                   "2a": (ob.topics_2a, "track2_recor", "doc_id"),
                   "2a_hist": (ob.topics_2a_hist, "track2_recor", "doc_id")}
        for split in ("train", "dev"):
            for name, (loader, track, key) in loaders.items():
                ours = {(r["domain"], r["qid"]): (r["query"], set(r.get("gold", [])))
                        for r in build_topics(DATA, name, split)}
                ref = {}
                for ddir in sorted((DATA / track).iterdir()):
                    ids, _ = ob.load_corpus(str(ddir / "documents.jsonl"), key)
                    queries, qids, gt = loader(str(ddir), split)
                    gt = ob.restrict_to_corpus(gt, set(ids))
                    for q, qid in zip(queries, qids):
                        if qid in gt:
                            ref[(ddir.name, qid)] = (q, set(gt[qid]))
                self.assertEqual(ours, ref, f"{name} {split}")

    def test_gold_matches_qrels(self):
        for split in ("train", "dev"):
            for name, qrels in (("1a", "qrels"), ("1b", "qrels_steps"), ("2a", "qrels")):
                topics = build_topics(DATA, name, split)
                track = topics[0]["track"]
                ours = {(r["domain"], r["qid"]): set(r["gold"]) for r in topics}
                ref = {}
                for ddir in sorted((DATA / track).iterdir()):
                    for line in (ddir / f"{qrels}_{split}.txt").read_text().splitlines():
                        if line.strip():
                            qid, _, doc, rel = line.split()
                            if int(rel) > 0:
                                ref.setdefault((ddir.name, qid), set()).add(doc)
                self.assertEqual(ours, ref, f"{name} {split}")


if __name__ == "__main__":
    unittest.main()
