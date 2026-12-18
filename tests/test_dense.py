import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from unittest import mock

from retrievers.dense import MODELS, doc_embeddings, pool, top_k

CFG = {"hf": "fake", "pooling": "cls", "normalize": True, "query_inst": "", "doc_inst": "D: ",
       "max_len_q": 8, "max_len_d": 8, "dtype": "float32", "source": "test"}


class TopK(unittest.TestCase):
    def test_top_k(self):
        q = np.array([[1.0, 0.0]], dtype=np.float32)
        d = np.array([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]], dtype=np.float32)
        [res] = top_k(q, d, ["a", "b", "c"], k=2)
        self.assertEqual(list(res), ["a", "c"])
        self.assertAlmostEqual(res["a"], 1.0, places=6)
        self.assertAlmostEqual(res["c"], 0.6, places=6)


class Pool(unittest.TestCase):
    def test_pooling(self):
        hidden = torch.tensor([[[1.0], [2.0], [3.0]], [[4.0], [5.0], [6.0]]])
        mask = torch.tensor([[1, 1, 0], [1, 1, 1]])  # right padding
        self.assertEqual(pool(hidden, mask, "cls").flatten().tolist(), [1.0, 4.0])
        self.assertEqual(pool(hidden, mask, "mean").flatten().tolist(), [1.5, 5.0])
        self.assertEqual(pool(hidden, mask, "last").flatten().tolist(), [2.0, 6.0])


class Cache(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.corpus = self.root / "documents.jsonl"
        self.corpus.write_text(json.dumps({"id": "d1", "content": "x"}) + "\n")
        self.calls = []

    def tearDown(self):
        self.tmp.cleanup()

    def encode(self, texts, inst):
        self.calls.append([inst + t for t in texts])
        return np.ones((len(texts), 2), dtype=np.float32)

    def _emb(self, cfg=CFG, track="track1_tempo"):
        return doc_embeddings(self.encode, cfg, "fake", track, "law", ["d1"], ["x"],
                              self.corpus, self.root / "cache")

    def test_cache_reuse_and_invalidate(self):
        first = self._emb()
        self.assertEqual(self.calls, [["D: x"]])  # doc instruction is prepended
        np.testing.assert_array_equal(self._emb(), first)
        self.assertEqual(len(self.calls), 1)  # reused
        self.corpus.write_text(json.dumps({"id": "d1", "content": "changed"}) + "\n")
        self._emb()
        self.assertEqual(len(self.calls), 2)  # corpus changed
        self._emb(cfg={**CFG, "max_len_d": 16})
        self.assertEqual(len(self.calls), 3)  # model settings changed

    def test_cache_path_has_track(self):
        self._emb(track="track1_tempo")
        self._emb(track="track2_recor")
        self.assertEqual(len(self.calls), 2)
        self.assertTrue((self.root / "cache/emb/fake/track1_tempo/law.npy").is_file())
        self.assertTrue((self.root / "cache/emb/fake/track2_recor/law.npy").is_file())

    def test_interrupted_rebuild_not_reused(self):
        self._emb()  # config A cached
        with mock.patch("retrievers.dense.json.dumps", side_effect=OSError("killed")):
            with self.assertRaises(OSError):  # B's vectors saved, then killed before its meta
                self._emb(cfg={**CFG, "max_len_d": 16})
        self._emb()
        self.assertEqual(len(self.calls), 3)  # A must not reuse B's vectors

    def test_unreadable_meta_is_a_miss(self):
        self._emb()
        Path(self.root / "cache/emb/fake/track1_tempo/law.json").write_text("{trunc")
        self._emb()
        self.assertEqual(len(self.calls), 2)


class TokenBatches(unittest.TestCase):
    """token_batches(lengths, budget, max_batch): which texts to encode together."""

    def batches(self, lengths, budget, max_batch=64):
        from retrievers.dense import token_batches
        return token_batches(lengths, budget, max_batch)

    def test_longest_first_and_packed_to_budget(self):
        # by length: 1(300), 3(300), 2(20), 4(7), 0(5); two 300s fill 2 * 300 = 600 exactly
        self.assertEqual(self.batches([5, 300, 20, 300, 7], budget=600), [[1, 3], [2, 4, 0]])

    def test_every_text_once_within_budget(self):
        lengths = [(i * 37) % 500 + 1 for i in range(100)]
        out = self.batches(lengths, budget=1000, max_batch=8)
        self.assertEqual(sorted(i for b in out for i in b), list(range(len(lengths))))
        for b in out:
            self.assertLessEqual(len(b), 8)
            self.assertLessEqual(len(b) * max(lengths[i] for i in b), 1000)
        flat = [lengths[i] for b in out for i in b]
        self.assertEqual(flat, sorted(flat, reverse=True))  # longest first

    def test_text_over_budget_goes_alone(self):
        self.assertEqual(self.batches([9000, 5, 6], budget=4096), [[0], [2, 1]])

    def test_max_batch_caps_short_texts(self):
        self.assertEqual([len(b) for b in self.batches([1] * 10, budget=1000, max_batch=4)],
                         [4, 4, 2])

    def test_empty(self):
        self.assertEqual(self.batches([], budget=100), [])


class Registry(unittest.TestCase):
    def test_query_and_doc_lengths(self):
        for name, cfg in MODELS.items():
            self.assertIn("max_len_q", cfg, name)
            self.assertIn("max_len_d", cfg, name)
            self.assertNotIn("max_len", cfg, name)

    def test_pinned_transformers_fails_fast(self):
        from retrievers.dense import Encoder
        with self.assertRaises(SystemExit) as cm:  # before trying to load "fake"
            Encoder({**CFG, "transformers": "0.0.1"})
        self.assertIn("--with transformers==0.0.1", str(cm.exception))

    def test_weights_fingerprint_local_dir(self):
        from retrievers.dense import weights_fingerprint
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "config.json").write_text("{}")
            (d / "model.safetensors").write_bytes(b"a")
            first = weights_fingerprint(str(d))
            (d / "model.safetensors").write_bytes(b"retrained")
            self.assertNotEqual(weights_fingerprint(str(d)), first)
        self.assertIsNone(weights_fingerprint("no-such-org/no-such-model-xyz"))


if __name__ == "__main__":
    unittest.main()
