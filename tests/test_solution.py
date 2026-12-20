import tempfile
import unittest
from pathlib import Path

import duckdb
import numpy as np
from i2i.batches import get_features
from i2i.train import metrics


class RecommenderTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.db = duckdb.connect()
        self.addCleanup(self.db.close)

    def write(self, name, sql):
        p = self.root / name / "s=0"
        p.mkdir(parents=True, exist_ok=True)
        self.db.sql(sql).write_parquet(str(p / "part.parquet"))

    def test_strict_rules_and_local_interests(self):
        self.write(
            "items",
            """SELECT * FROM (VALUES (-1,11,7,10),(2,11,7,20),(3,11,7,10),
                                   (4,11,7,10),(5,11,8,10),(6,12,7,10)) t(i,mc,rg,loc)""",
        )
        self.write(
            "live",
            """SELECT u,i,t,k::UTINYINT AS k FROM (VALUES
                    (1,-1,-50,0),(1,3,-40,1),(1,2,-30,0),(1,4,0,2),
                    (2,2,-50,2),(2,-1,-5,0),(3,5,-3,0)) t(u,i,t,k)""",
        )
        self.write(
            "test",
            """SELECT * FROM (VALUES ('a',1,-1,-50),('b',2,-1,-5),
                               ('c',3,5,-3),('d',4,-1,-2)) t(rid,u,a,ta)""",
        )
        x, ids, _, ptr, _, rid = get_features(self.root, 0, 0)
        rows = {r: set(ids[lo:hi]) for r, lo, hi in zip(rid, ptr, ptr[1:])}
        self.assertEqual(rows, {"a": {2, 3}, "b": {3, 4}, "c": set(), "d": {2, 3, 4}})
        self.assertTrue(np.isfinite(x).all())

    def test_holdout(self):
        self.write(
            "hist",
            """SELECT u,i,t,k::UTINYINT AS k,9 AS mc,8 AS rg,1 AS loc FROM (VALUES
                   (1,1,-101,0),(2,2,-102,0),(1,3,-150,2),(1,3,-99,2),
                   (1,2,-99,2),(1,4,-98,2),(1,1,-96,2)) t(u,i,t,k)""",
        )
        _, ids, y, _, ny, _ = get_features(self.root, 0, -100)
        self.assertEqual(ids.tolist(), [2])
        self.assertEqual(y.tolist(), [1])
        self.assertEqual(ny.tolist(), [1])

    def test_future_changes_labels_only(self):
        # Будущее сообщение меняет только метку.
        cut = -86410

        def compute(positive):
            self.write(
                "hist",
                f"""SELECT u,i,t,k::UTINYINT AS k,9 AS mc,8 AS rg,1 AS loc FROM (VALUES
                    (1,1,{cut},0),(2,2,{cut-20},0),(3,3,{cut-10},0),
                    (1,{positive},{cut+86400},2),(1,{5-positive},{cut+86401},2))
                    t(u,i,t,k)""",
            )
            return get_features(self.root, 0, cut)

        left = compute(2)
        right = compute(3)
        for column in (0, 1, 3, 4):
            np.testing.assert_array_equal(left[column], right[column])
        self.assertEqual(left[4].tolist(), [1])
        self.assertEqual(left[1][left[2] == 1].tolist(), [2])
        self.assertEqual(right[1][right[2] == 1].tolist(), [3])

    def test_equal_times_do_not_depend_on_parquet_order(self):
        self.write("items", "SELECT i::INTEGER i, 1 mc, 2 rg, 3 loc FROM range(4) r(i)")
        self.write("test", "SELECT 'q' rid, 0 u, 0 a, -15 ta")

        def compute(direction):
            # На границе лимита в 250 покупателей время совпадает.
            self.write(
                "live",
                f"""SELECT u::INTEGER u, i::INTEGER i, -15 t, 0::UTINYINT k
                    FROM range(1, 270) r(u), LATERAL (VALUES (0), (1 + u % 3)) v(i)
                    ORDER BY u {direction}, i""",
            )
            return get_features(self.root, 0, 0)

        left, right = compute("ASC"), compute("DESC")
        np.testing.assert_array_equal(left[0], right[0])
        np.testing.assert_array_equal(left[1], right[1])

    def test_empty_and_tenth_positions(self):
        scores = np.arange(11, 0, -1, dtype=float)
        m = metrics(scores, np.array([0] * 9 + [1, 1]), np.array([0, 11]), np.array([1, 2]))
        self.assertAlmostEqual(m["Recall@100"], 0.5)
        self.assertAlmostEqual(m["NDCG@10"], 0.5 / np.log2(11) / (1 + 1 / np.log2(3)))

    def test_macro_metrics_including_missed_positives(self):
        m = metrics(
            np.array([2.0, 1.0, 3.0]),
            np.array([0, 1, 0]),
            np.array([2, 1]),
            np.array([2, 1]),
        )
        self.assertAlmostEqual(m["NDCG@10"], 0.5 / (np.log2(3) + 1))
        self.assertAlmostEqual(m["Recall@100"], 0.25)

    def test_reserve_after_previous_contacts(self):
        self.write(
            "items",
            "SELECT i::INTEGER AS i, 1 AS mc,1 AS rg,1 AS loc FROM range(160) t(i)",
        )
        self.write(
            "live",
            "SELECT 1 AS u, i::INTEGER AS i, -12 AS t, 2::UTINYINT AS k FROM range(140) t(i)",
        )
        self.write("test", "SELECT 'q' AS rid,1 AS u,140 AS a,-3 AS ta")
        _, ids, _, _, _, _ = get_features(self.root, 0, 0)
        self.assertEqual(sorted(ids.tolist()), list(range(141, 160)))


if __name__ == "__main__":
    unittest.main()
