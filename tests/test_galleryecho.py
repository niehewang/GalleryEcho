import importlib.util
import unittest

import numpy as np

from galleryecho import enroll, observed, rank_p, signed
from galleryecho import active, benchmark, inference, readout, relabel, transfer


class VerificationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.local, cls.vectors, cls.replies = benchmark.synthetic()
        cls.plans, _ = benchmark.register(cls.local, cls.vectors, 87606, exact_panel=True)

    def test_agreement_and_id_renaming(self):
        q, x = enroll(self.local[..., :10])
        ids, ref = self.plans["Delta"]
        np.testing.assert_equal(q, ids)
        renamed = self.local * 43 + np.arange(28).reshape(7, 4, 1, 1)
        q2, x2 = enroll(renamed[..., :10])
        np.testing.assert_equal(q2, q)
        np.testing.assert_equal(x2, x)
        y = self.replies[:, ids, :10]
        scores, _, hits = readout.compare(ref, y)
        h = np.stack([observed(a * 31 + 8) for a in y])
        np.testing.assert_equal(hits, h)
        np.testing.assert_allclose(scores[:, 0], signed(x, h), rtol=0, atol=1e-12)

    def test_matching_and_scores(self):
        for ids, _ in self.plans.values():
            self.assertEqual(len(set(ids)), 16)
        greedy, exact = [abs(self.plans[k][1]["z"]).sum() for k in ("Delta", "Exact")]
        self.assertGreaterEqual(exact, greedy)
        scores = np.stack(list(benchmark.replay(self.plans, self.replies)))
        self.assertEqual(scores.shape, (9, 16, len(self.replies)))
        self.assertTrue(np.isfinite(scores).all())

    def test_invalid_and_constant_rows(self):
        with self.assertRaises(ValueError):
            observed(np.array([[1, 1], [1, 2]]))
        with self.assertRaises(ValueError):
            enroll(self.local, 15)
        local = np.broadcast_to(np.arange(10), (7, 4, 32, 10))
        q, x = enroll(local)
        np.testing.assert_equal(q, np.arange(16))
        self.assertEqual(float(signed(x, observed(local[0, 0, q]))), 0.0)

    def test_symmetric_rank_and_ties(self):
        rng = np.random.default_rng(98)
        bank = rng.random((20, 4, 32, 30)).argsort(axis=-1)[..., :10]
        q, x = enroll(bank, rank_test=True)
        perm = rng.permutation(20)
        q1, z = enroll(bank[perm], rank_test=True)
        np.testing.assert_equal(q, q1)
        np.testing.assert_equal(x[perm], z)
        h = observed(bank[0, 0, q])
        p = rank_p(x, h)
        np.testing.assert_equal(rank_p(z, h), p[perm])
        self.assertLessEqual((p <= 0.05).sum(), 1)
        np.testing.assert_equal(rank_p(np.zeros_like(x), h), np.ones(20))

    def test_calibration_and_paired_draws(self):
        scores = np.array([39.0, 37.0, 36.0]).reshape(1, 1, 1, 3)
        calib = np.arange(39.0).reshape(1, 1, 1, 39)
        a = inference.calibration(scores, calib)
        self.assertEqual(a["rank_from_top"], 2)
        self.assertEqual(a["methods"][0]["true_positives"], 1)
        self.assertEqual(a["methods"][0]["false_positives"], 0)
        paired = inference.infer(np.repeat(scores, 2, axis=0), repetitions=20)
        self.assertEqual(paired["contrasts"][0]["ci95"], [0.0, 0.0])

    def test_lineage_rounding(self):
        from fractions import Fraction
        from galleryecho.reproduce import four_places, lineage_summary, rows

        records = [r for r in rows("lineage") if r["name"] == "SharedOrder"]
        exact = lineage_summary(records)
        self.assertEqual(exact, (Fraction(153, 160), Fraction(83, 120), Fraction(3, 20)))
        self.assertEqual(tuple(map(four_places, exact)), ("0.9563", "0.6917", "0.1500"))

    def test_retention_limit(self):
        hist = np.array([1, 0]).reshape(1, 1, 2, 1)
        rows = relabel.analyze(hist, [[1]], [[0]])["rows"]
        for row in rows:
            self.assertAlmostEqual(row["auc"], 0.5 + 0.5 * row["q"] ** 2)

    def test_proxy_transfer(self):
        fit = transfer.fit(self.local[1:], self.vectors[1:])
        plans = fit.plan(self.local[0], self.vectors[0], budget=16, depths=(5,))
        self.assertEqual(len(set(plans[5]["Transfer"]["ids"])), 16)

    def test_sequential_budget(self):
        local = np.tile(self.local[..., :10], (5, 1, 1, 1))
        designs = active.register(local)

        def feedback(method, step, query):
            return np.array(
                [len(set(self.replies[0, i, :10]) & set(self.replies[0, j, :10])) for i, j in query]
            )

        ids, _, hits = active.schedule(
            designs["j0_x"], designs["j0_uv"], designs["j0_base"], 64, 1, feedback
        )
        for panel, h in zip(ids[:, 0], hits[:, 0]):
            self.assertEqual(len(set(panel)), 32)
            np.testing.assert_equal(h, observed(self.replies[0, panel, :10]))


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch extension")
class TrainingTests(unittest.TestCase):
    def test_replay_and_stable_ranking(self):
        import torch
        from galleryecho import service, variants, train

        torch.set_num_threads(1)
        q = torch.zeros(1, 3)
        ids, ties = service.search(q, torch.zeros(6, 3), k=4)
        np.testing.assert_equal(ids, [[0, 1, 2, 3]])
        np.testing.assert_equal(ties, np.ones(4))
        x, y, nc, _, _ = train.inputs(train.example(), "cpu")
        record = {}
        heads = list(service.learn(x, y, nc, 87606, record))
        self.assertEqual([ep for ep, _, _ in heads], [4, 8])
        replay = variants.challenge(
            x,
            y,
            nc,
            87606,
            torch.from_numpy(record["init"]),
            torch.from_numpy(record["order1"]),
            "Replay",
        )
        self.assertTrue(torch.equal(heads[-1][1], replay))
