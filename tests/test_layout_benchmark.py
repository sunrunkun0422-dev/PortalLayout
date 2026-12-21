"""Regression tests for the fixed cohorts, paired controls, resumption and denominators."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from portallayout.evaluation.benchmark_cases import (
    ZIND, STANFORD, SEEDS, build, case_key, draw_two, read, save, signature,
)
from portallayout.evaluation.benchmark_runner import checked_result, engines, portal_pairs
from portallayout.evaluation.benchmark_report import (
    average, draw_audit, evaluate, predictions, replay,
)
from portallayout.evaluation.benchmark_statistics import aggregate, interval, paired, stability


class TestDesign(unittest.TestCase):
    def test_worker_boundary_does_not_split_rooms_or_draws(self):
        from tools.run_layout_benchmark import poly_batches
        cases = [dict(group=k, rooms={"r": [None]*n}) for k, n in
                 (("a", 2), ("b", 10), ("b", 2), ("c", 124), ("d", 4), ("e", 3), ("f", 7))]
        self.assertEqual(list(poly_batches(cases, limit=2)), [["a", "b"], ["c"], ["d", "e"], ["f"]])

    def test_singleton_zero_and_duplicate_stations(self):
        rooms = {"a": [], "b": [{"center": [1, 1]}],
                 "c": [{"center": [0, 0]}, {"center": [0.00009, 0]}, {"center": [2, 3]}]}
        draw = draw_two(rooms, 1)
        self.assertEqual([0, 1, 2], list(map(len, draw.values())))
        self.assertNotIn(rooms["c"][1], draw["c"])

    @unittest.skipUnless(ZIND.exists() and STANFORD.exists(), "local benchmark datasets")
    def test_actual_preregistered_groups_and_draws(self):
        cases, manifest = build()
        self.assertEqual(len(cases), 566)
        self.assertEqual(len(manifest["legacy"]), 196)
        self.assertEqual(sum(len(engines(c)) for c in cases), 1443)
        self.assertEqual(len(set(map(case_key, cases))), len(cases))
        z = [c for c in cases if not c["draw"] and c["dataset"] == "zind"]
        self.assertEqual(len({c["group"].split("/")[0] for c in z}), 141)
        self.assertEqual(sum(min(map(len, c["rooms"].values())) >= 1 for c in z), 155)
        paired_rooms = [sum(len(v) > 1 for v in c["rooms"].values()) for c in z]
        self.assertEqual(sum(n for n in paired_rooms if n >= 2), 987)
        self.assertEqual(sum(n >= 2 for n in paired_rooms), 216)
        audit = list(draw_audit(cases))
        s = [r for r in audit if r["dataset"] == "stanford"]
        self.assertEqual(sum(v["added"] for v in s), 213)
        self.assertFalse(any(v["reordered"] for v in s))
        strict = [r for r in audit if r["group"] in manifest["strict"]]
        self.assertEqual(len(strict), 57 * 5)
        for n in range(1, 6):
            self.assertEqual(sum(v["added"] for v in strict if v["draw"] == n), 138)
        pairs = [c for c in cases if c["dataset"] == "stanford" and c["draw"] == 1]
        self.assertEqual(sum(len(portal_pairs(c)["123"]["C"]) for c in pairs), 160)

    def test_resume_rejects_modified_output_and_input(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "result.json"
            save(path, dict(case=signature({"x": 1}), contract="a", predictions={}, checksum=signature({})))
            checked_result(path, {"x": 1}, "a")
            for case, contract in (({"x": 2}, "a"), ({"x": 1}, "b")):
                with self.assertRaises(ValueError):
                    checked_result(path, case, contract)
            save(path, dict(read(path), predictions={"new": 2}))
            with self.assertRaises(ValueError):
                checked_result(path, {"x": 1}, "a")

    def test_fixed_single_without_filling_empty_rooms(self):
        case = dict(draw=1, rooms={"a": [], "b": [1], "c": [2, 3]})
        raw = {"portal": {s: {k: {"b": {"xy": "single"}, "c": {}} for k in "BC"} for s in SEEDS},
               "joint": {"c": {"xy": "joint"}}}
        arms = dict(predictions(case, raw))
        self.assertEqual(arms["A2"]["poly"], {"b": {"xy": "single"}, "c": {"xy": "joint"}})
        raw["portal"]["3407"]["B"]["b"] = {}
        with self.assertRaises(ValueError):
            dict(predictions(case, raw))


class TestStatistics(unittest.TestCase):
    def test_paired_difference_of_gains(self):
        units = {("001/f1", ""): {a: {"iou2d": v} for a, v in
                zip(("C2", "C1", "A3", "A2"), (.9, .5, .7, .6))}, ("001/f2", ""): {}}
        result = paired(units, ("C2", "C1", "A3", "A2"), "iou2d", "zind", True)
        self.assertAlmostEqual(result["delta"], .3)
        self.assertEqual((result["valid"], result["n"]), (1, 2))
        self.assertIsNone(result["low"])
        self.assertEqual(interval([("a/f", 1.), ("b/f", 1.)]), (1., 1.))

    def test_pending_is_not_failure_or_completed_mean(self):
        unit = dict(dataset="stanford", room="area_1:office_1", group="area_1", available=2)
        summary, diffs = aggregate([dict(unit, arm="C1", iou2d=.8, draw=1)],
                                   [unit, dict(unit, room="area_1:office_2")])
        a = next(r for r in summary if r["subset"] == "all" and r["arm"] == "C1")
        self.assertEqual((a["n"], a["evaluated"], a["n_iou2d"]), (2, 1, 1))
        self.assertIsNone(a["iou2d"])
        self.assertTrue(all(x["delta"] is None for x in diffs))

    def test_missing_seed_and_absent_replay(self):
        rows = [dict(seed=s, status="ok", iou2d=.7) for s in SEEDS]
        self.assertAlmostEqual(average(rows)["iou2d"], .7)
        rows[1].update(status="failed", iou2d=None)
        self.assertIsNone(average(rows)["iou2d"])
        case = dict(group="0528/floor_01", room="", draw=0, arm="C2", iou2d=None,
                    room_iou=None, dataset="zind")
        self.assertEqual([v["passed"] for v in replay([case], [])], [False, False])

    def test_floor_average_uses_only_complete_seed_rooms(self):
        gt = dict(status="ok", xy=[[0, 0], [0, 1], [1, 1], [1, 0]])
        bad = dict(status="failed")
        miss = dict(status="ok", xy=[[2, 0], [2, 1], [3, 1], [3, 0]])
        case = dict(dataset="zind", rooms={"a": [1], "b": [2]}, draw=0)
        panel = dict(gt={"a": gt, "b": gt}, counts={"a": 1, "b": 1}, draws={})
        predictions = {s: {"a": gt, "b": bad if s == "123" else miss} for s in SEEDS}
        rows, _ = evaluate(case, {}, "C2", predictions, panel)
        floor = next(r for r in rows if not r["room"])
        self.assertEqual(floor["predicted"], 1)
        self.assertEqual(floor["room_iou"], 1.)
        self.assertAlmostEqual(floor["iou2d"], 2/3)
        self.assertIn("partial", floor["status"])

    def test_stability_needs_complete_draws(self):
        rows = [dict(strict=True, group=str(i), draw=j, arm="C1", iou2d=j * .1)
                for i in range(14) for j in range(1, 6)]
        stat = lambda: next(x for x in stability(rows) if x["arm"] == "C1")
        self.assertAlmostEqual(stat()["mean"], .3)
        rows.pop()
        self.assertIsNone(stat()["mean"])


if __name__ == "__main__":
    unittest.main()
