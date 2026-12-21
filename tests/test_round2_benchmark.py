"""Run with the PolyLayout interpreter and the standard unittest runner."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from portallayout.evaluation import benchmark_cases as bc, round2_benchmark as scores


def box(x):
    return dict(status="ok", xy=[[x, 0], [x+1, 0], [x+1, 1], [x, 1]],
                floor_m=0., height_m=3.)


class BenchmarkTest(unittest.TestCase):
    def setUp(self):
        workspace = TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name)
        self.archive = self.root / "old"
        for mock in (patch.object(bc, "DEFAULT_ROOT", self.archive),
                     patch.object(scores.geometry, "truth", side_effect=lambda case: {
                         r: box(i) for i, r in enumerate(case["rooms"])})):
            mock.start()
            self.addCleanup(mock.stop)

    def fixture(self, draw=0, stanford=False):
        dataset = "stanford" if stanford else "zind"
        group = "area_1" if stanford else "1234/floor_00"
        field = "uid" if stanford else "observation_id"
        primary = "area_1:office_1" if stanford else "multi"
        rooms = {primary: [{field: str(i)} for i in range(3)]}
        if not (draw or stanford):
            rooms.update(single=[{field: "3"}], empty=[])
        full = bc.make_case(dataset, group, rooms, 0)
        case = (bc.make_case(dataset, group, {primary: rooms[primary][1:]}, draw)
                if draw else full)
        key = bc.case_key(case)
        manifest = dict(strict=[group] if draw else [], cases={})
        for entry in (case, full):
            name = bc.case_key(entry)
            bc.save(self.archive / "inputs" / (name + ".json"), entry)
            manifest["cases"][name] = bc.signature(entry)
        bc.save(self.archive / "manifest.json", manifest)

        observed = {r: box(i) for i, (r, vs) in enumerate(case["rooms"].items()) if vs}
        portal = {s: dict(B=observed, C=observed) for s in bc.SEEDS}
        for kind in scores.benchmark_runner.engines(case):
            engine = "portal" if kind == "portal" else "poly"
            bc.save(self.archive / (engine + "_contract.json"), dict(engine=engine))
            preds = portal if kind == "portal" else {primary: box(0)}
            path = scores.benchmark_runner.checkpoint(self.archive, case, kind)
            bc.save(path, dict(contract=bc.signature(dict(engine=engine)),
                               case=bc.signature(case), kind=kind,
                               checksum=bc.signature(preds), predictions=preds))
        dst = self.root / "predictions"
        contract = dict(seeds=[123])
        adapter = Path(scores.__file__).parents[1] / "continuation/round2_full.py"
        spec = dict(pipeline=bc.signature(contract), source=bc.sha(adapter),
                    benchmark=bc.sha(self.archive / "manifest.json"))
        bc.save(dst / "contract.json", contract)
        bc.save(dst / "benchmark_contract.json", spec)
        ids = {r: [v[field] for v in vs] for r, vs in case["rooms"].items()}
        preds = {f"{model}_123/{arm}": observed for model in ("Z3", "Z5")
                 for arm in ("one", "A0", "C0", "A4", "A7")}
        self.path = dst / "benchmark" / (key + ".json")
        bc.save(self.path, dict(run=bc.signature(spec), predictions=preds, ids=ids,
                                checksum=bc.signature(preds)))
        return key

    def test_no_view_in_denominator_and_identical_single_view(self):
        rows, unions = scores.score_case(self.root, self.fixture())
        self.assertEqual((len(rows), len(unions)), (42, 14))
        for row in unions:
            self.assertEqual((row["split"], row["available"], row["views"]), ("floors", 4, "all"))
            self.assertEqual((row["observed"], row["room_count"], row["predicted"]), (2, 3, 2))
            self.assertAlmostEqual(row["iou2d"], 2/3)
        empty = [r for r in rows if r["uid"].endswith("/empty")]
        self.assertEqual(len(empty), 14)
        self.assertTrue(all(r["status"] == "no_view" and r["iou2d"] is None for r in empty))
        single = [r for r in rows if r["model"] == "Poly" and r["shared_single"]]
        self.assertEqual([(r["arm"], r["seed"], r["iou3d"]) for r in single], [("joint", 0, 1.)])

    def test_strict_ordered_draw_and_available_view_count(self):
        rows, _ = scores.score_case(self.root, self.fixture(draw=5))
        self.assertEqual({(r["split"], r["draw"], r["views"], r["available"], r["inputs"])
                          for r in rows}, {("strict", 5, "2", 3, 2)})
        self.assertEqual({r["arm"] for r in rows if r["model"] == "Poly"}, {"stock", "joint"})
        self.assertEqual({r["seed"] for r in rows if r["arm"] == "C1"}, {123, 3407, 2026})

    def test_stanford_identity_and_invalid_solver_output(self):
        key = self.fixture(stanford=True)
        result = bc.read(self.path)
        result["predictions"]["Z5_123/A7"]["area_1:office_1"] = dict(status="fit_failed")
        result["checksum"] = bc.signature(result["predictions"])
        bc.save(self.path, result)
        rows, unions = scores.score_case(self.root, key)
        self.assertTrue(all(r["uid"] == "area_1:office_1" and r["split"] == "expanded" for r in rows))
        self.assertEqual(sum(r["status"] == "fit_failed" for r in rows), 1)
        self.assertEqual(sum(r["status"] == "partial" for r in unions), 1)

    def test_camera_order_checksums_and_shared_single(self):
        key = self.fixture()
        result = bc.read(self.path)
        result["ids"]["multi"].reverse()
        bc.save(self.path, result)
        with self.assertRaisesRegex(ValueError, "camera IDs"):
            scores.score_case(self.root, key)
        result["ids"]["multi"].reverse()
        result["predictions"]["Z3_123/A0"]["single"] = box(7)
        bc.save(self.path, result)
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            scores.score_case(self.root, key)
        result["checksum"] = bc.signature(result["predictions"])
        bc.save(self.path, result)
        with self.assertRaisesRegex(ValueError, "single-view mismatch"):
            scores.score_case(self.root, key)
