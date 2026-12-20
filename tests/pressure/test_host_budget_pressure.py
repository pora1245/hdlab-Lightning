"""CPU counter injection for §4.5. Never allocates a large mapping."""
from dataclasses import replace
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from p0_common import GIB, QWEN_TABLE
from p0_verify.host_budget import Sample, placement, I64_MAX

BASE = Sample(304 * GIB, 158 * GIB, 314 * GIB, 10 * GIB, 8 * GIB)


class HostBudget(unittest.TestCase):
    def test_worked_examples(self):
        for size, backing, ram, budget in (
            (QWEN_TABLE, "tmpfs", 247.72, 109.72),
            (QWEN_TABLE, "page_cache", 247.72, 158),
            (16 * GIB, "locked", 280, 158),
            (round((94.415 + 2.861 + 16 + .293) * GIB), "locked", 182.43, 158),
            (round(189.13 * GIB), "locked", 106.87, 106.87),
        ):
            with self.subTest(backing=backing, size=size):
                snapshot = placement(BASE, size, backing)
                b = snapshot.budget()
                self.assertEqual(b["resident_table_bytes"], size)
                self.assertEqual(round(b["host_headroom"] / GIB, 2), ram)
                self.assertEqual(round(b["bundle_budget"] / GIB, 2), budget)
                full = snapshot.reserve(b["bundle_budget"])
                self.assertEqual(full.budget()["bundle_budget"], 0)
                self.assertRaises(ValueError, full.reserve, 1)
                self.assertRaises(ValueError, snapshot.reserve, b["bundle_budget"] + 1)
        self.assertEqual(placement(BASE, QWEN_TABLE, "tmpfs").shm_free, 158 * GIB - QWEN_TABLE)
        self.assertRaises(ValueError, placement, BASE, round(189.13 * GIB), "tmpfs")

    def test_clamps(self):
        for change in (dict(available=50 * GIB, cache_tables=QWEN_TABLE),
                       dict(cgroup_limit=0), dict(pending_shm=I64_MAX),
                       dict(pending_cgroup=I64_MAX), dict(unaccounted_pinned=I64_MAX),
                       dict(pending_reservations=I64_MAX)):
            self.assertEqual(replace(BASE, **change).budget()["bundle_budget"], 0)

    def test_asynchronous_charges(self):
        s = replace(BASE, cgroup_limit=22 * GIB, pending_shm=GIB,
                    unaccounted_pinned=2 * GIB, pending_cgroup=3 * GIB)
        s = s.reserve(4 * GIB).reserve(3 * GIB)  # old and replacement still live
        self.assertEqual(s.budget()["bundle_budget"], 2 * GIB)
        self.assertEqual(s.budget()["shm_free"], 150 * GIB)
        self.assertEqual(s.budget()["host_headroom"], 287 * GIB)
        observed = replace(s, cgroup_used=17 * GIB, pending_cgroup=3 * GIB,
                           available=297 * GIB, pending_reservations=0)
        self.assertEqual(observed.budget(), s.budget())

    def test_invalid(self):
        for key in vars(BASE):
            for bad in (-1, True, None, 1 << 63):
                self.assertRaises(ValueError, replace(BASE, **{key: bad}).budget)
        self.assertRaises(ValueError, replace(BASE, pinned_tables=I64_MAX, cache_tables=1).budget)


if __name__ == "__main__":
    unittest.main()
