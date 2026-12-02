import hashlib
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from rime.common import protocol as p  # noqa: E402


class WorkedExampleTest(unittest.TestCase):
    def test_ps_appendix_a_worked_example(self):
        # Clarified PS Appendix A: seed 123, facts_and_names, r=1, n=10 -> 0, 8, 1
        self.assertEqual(p.draw_positions(123, "facts_and_names", 1, 10)[:3], [0, 8, 1])

    def test_hash_is_plain_utf8_without_newline(self):
        self.assertEqual(p.hash_int("a|b"), int(hashlib.sha256(b"a|b").hexdigest(), 16))


class SelectionTest(unittest.TestCase):
    def test_order_follows_hash(self):
        ids = ["t1/a", "t1/b", "t2/c", "t3/d"]
        order = p.selection_order(7, "part2_items_hi", ids)
        hashes = [p.hash_int(f"7|part2_items_hi|{i}") for i in order]
        self.assertEqual(hashes, sorted(hashes))
        self.assertEqual(sorted(order), sorted(ids))

    def test_select_takes_first_m_and_none_takes_all(self):
        ids = [f"x{i}" for i in range(10)]
        full = p.selection_order(1, "s", ids)
        self.assertEqual(p.select(1, "s", ids, 3), full[:3])
        self.assertEqual(p.select(1, "s", ids, None), full)

    def test_input_order_does_not_matter(self):
        ids = [f"x{i}" for i in range(20)]
        self.assertEqual(p.selection_order(5, "s", ids), p.selection_order(5, "s", list(reversed(ids))))

    def test_rejects_bad_seed_and_duplicates(self):
        for bad in (-1, "5", 1.0, True):
            with self.assertRaises(ValueError):
                p.selection_order(bad, "s", ["a"])
        with self.assertRaises(ValueError):
            p.selection_order(1, "s", ["a", "a"])

    def test_ids(self):
        self.assertEqual(p.pooled_id("9984", "mai_001"), "9984/mai_001")
        self.assertEqual(p.ranking_pair_id("t2/b", "t1/a"), "t1/a~t2/b")


class BootstrapTest(unittest.TestCase):
    def test_items_sorted_by_utf8_bytes(self):
        self.assertEqual(p.sort_items(["b", "B", "a"]), ["B", "a", "b"])

    def test_replicates_use_sorted_items_and_are_paired(self):
        vals = {"a": 0.0, "b": 1.0, "c": 0.5}
        stat = lambda ids: sum(vals[i] for i in ids) / len(ids)  # noqa: E731
        r1 = p.bootstrap_replicates(3, "m", ["c", "a", "b"], stat, replicates=5)
        r2 = p.bootstrap_replicates(3, "m", ["a", "b", "c"], stat, replicates=5)
        self.assertEqual(r1, r2)
        first = p.draw_positions(3, "m", 1, 3)
        self.assertAlmostEqual(r1[0], sum([0.0, 1.0, 0.5][k] for k in first) / 3)

    def test_ci_positions_24_and_974(self):
        lo, hi = p.ci_from_replicates(list(range(999, -1, -1)))
        self.assertEqual((lo, hi), (24, 974))
        with self.assertRaises(ValueError):
            p.ci_from_replicates([1.0] * 999)

    def test_mean_replicates(self):
        self.assertEqual(p.mean_replicates([0.0, 1.0], [1.0, 1.0], [2.0, 1.0]), [1.0, 1.0])
        with self.assertRaises(ValueError):
            p.mean_replicates([1.0], [1.0, 2.0])

    def test_draw_positions_validation(self):
        with self.assertRaises(ValueError):
            p.draw_positions(1, "m", 0, 5)
        with self.assertRaises(ValueError):
            p.draw_positions(1, "m", 1, 0)


if __name__ == "__main__":
    unittest.main()
