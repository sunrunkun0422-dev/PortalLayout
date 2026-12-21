"""CPU-only checks of the paired PolyLayout runner and archived Stanford inputs."""
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np

from portallayout.evaluation import benchmark_poly as poly
from portallayout.evaluation.benchmark_cases import stanford_cases


VERTICES = [[x, y, z] for x, y in [(1, 1), (2, 1), (1, 2)] for z in (1., 3.5)]
FACES = [[0, 4, 2], [1, 3, 5]]


def fake_layout():
    item = Mock()
    item.verts.cpu.return_value.numpy.return_value = np.asarray(VERTICES)
    item.faces.cpu.return_value.numpy.return_value = np.asarray(FACES)
    return item


class TestBenchmarkPoly(unittest.TestCase):
    def test_host_staging_matches_multiscale_cat(self):
        import torch

        class Extractor:
            scales = [1, 4]

            def __call__(self, batch):
                img = batch["image"]
                return {"f": [img, img[:, :, ::4, ::4]], "w": [img[:, :1], img[:, :1, ::4, ::4]]}

        images = torch.arange(19 * 3 * 16 * 16).reshape(19, 3, 16, 16)
        expected = poly.joint._pyramid(torch, Extractor(), images, "cpu")
        actual = poly._pyramid(torch, Extractor(), images, "cpu")
        for a, b in zip(actual, expected):
            for name in b:
                self.assertTrue(torch.equal(a[name], b[name]))

    def test_native_frame_and_winding(self):
        standard = poly._prediction(VERTICES, FACES, False)
        reflected = poly._prediction(VERTICES, FACES, True)
        self.assertEqual(standard["vertices"], VERTICES)
        self.assertEqual(standard["faces"], FACES)
        self.assertEqual(reflected["faces"], [f[::-1] for f in FACES])
        self.assertEqual(reflected["vertices"], [[-x, y, z] for x, y, z in VERTICES])
        self.assertEqual(reflected["xy"], [[-1, 1], [-2, 1], [-1, 2]])
        self.assertEqual(reflected["floor_m"], 1.)
        self.assertEqual(reflected["height_m"], 2.5)
        with self.assertRaisesRegex(ValueError, "vertices"):
            poly._prediction(VERTICES[:-1], FACES, False)
        with self.assertRaisesRegex(ValueError, "faces"):
            poly._prediction(VERTICES, [[1, 2, 6]], True)

    def test_no_multi_view_room_requires_no_model(self):
        case = dict(dataset="zind", group="x", rooms={"single": [{}], "empty": []})
        with patch.object(poly.backend, "_model") as model:
            self.assertEqual(poly.run(case, Path("."), "cpu"), {})
            model.assert_not_called()

    @unittest.skipUnless(sys.version_info >= (3, 10), "PolyLayout runner requires Python >= 3.10")
    def test_single_qualifying_room_and_ordered_redraw(self):
        d = SimpleNamespace(torch=SimpleNamespace(inference_mode=nullcontext),
                            collate=lambda vals: {"image": vals})
        views = [dict(id=i) for i in range(4)]
        case = dict(dataset="zind", group="x", budget="all",
                    rooms={"single": views[:1], "valid": views[1:], "empty": []})

        def prepare(_, conf, missing, cache, device, seed):
            self.assertEqual(seed, 74)
            self.assertEqual([v["id"] for v in missing.values()], [1, 2, 3])
            return {k: [v["id"]] * 4 for k, v in missing.items()}

        with TemporaryDirectory() as name, patch.object(poly.backend, "_deps", return_value=d), \
                patch.object(poly.backend, "_model", return_value=(None, None)), \
                patch.object(poly, "_zind_views", side_effect=prepare) as load, \
                patch.object(poly.floor, "original", return_value=[fake_layout()]) as original, \
                patch.object(poly, "_joint", return_value=[fake_layout()]) as joint:
            with self.assertRaisesRegex(ValueError, "two-view"):
                poly.run(case, Path(name), "cuda", stock=True)
            results = poly.run(case, Path(name), "cuda")
            self.assertEqual(list(results), ["valid"])
            self.assertEqual(joint.call_args.args[3]["valid"]["image"], [1] * 4 + [2] * 4 + [3] * 4)
            self.assertEqual(joint.call_args.args[4:6], (74, 74))
            case["budget"] = "two"
            case["rooms"]["valid"] = [views[3], views[1]]
            poly.run(case, Path(name), "cuda", stock=True)
            poly.run(case, Path(name), "cuda")
            self.assertEqual(original.call_args.args[3], joint.call_args.args[3])
            self.assertEqual(joint.call_args.args[3]["valid"]["image"], [3] * 4 + [1] * 4)
            self.assertEqual(load.call_count, 1)

    def test_large_scale_stream_releases_interpolator_on_failure(self):
        interp = Mock()
        opt = SimpleNamespace(cost_fn=SimpleNamespace(interpolator=interp))
        model = SimpleNamespace(optimizer=[opt])
        rows = [{"camera": object()}]
        pyramid = [[{"feature_maps": SimpleNamespace(nbytes=6 * 2**30)}]]
        dense = Mock()
        dense.cpu.return_value.device = "cpu"
        target = SimpleNamespace(device="cuda")

        def fail(*args):
            f = args[-1][0]["F"]
            opt.cost_fn.interpolator(f, target, return_gradients=True)
            opt.cost_fn.interpolator(f, target)
            raise RuntimeError("interrupted")

        with patch.object(poly.joint, "_measurements", return_value={"F": dense}), \
                patch.object(poly.joint, "_optimize", side_effect=fail):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                poly._solve(None, model, 0, None, None, None, rows, pyramid, "cuda")
        dense.cpu.return_value.to.assert_called_once_with("cuda")
        self.assertEqual(interp.call_count, 2)
        self.assertIs(opt.cost_fn.interpolator, interp)

    @unittest.skipUnless((poly.ARCHIVE / "run/poly_stream").is_dir() and poly.PAIRS.exists(),
                         "Local Stanford inference archive not available")
    def test_all_published_stanford_pairs_match_archive(self):
        total = 0
        with patch.object(poly.backend, "_model") as model:
            for case in stanford_cases():
                if case["budget"] != "two":
                    continue
                rows = poly.run(case, Path("."), "cpu", stock=True)
                self.assertEqual(list(rows), list(case["rooms"]))
                self.assertTrue(all(r["height_m"] > 0 for r in rows.values()))
                total += len(rows)
                next(iter(case["rooms"].values())).reverse()
                with self.assertRaisesRegex(ValueError, "pair or order"):
                    poly.run(case, Path("."), "cpu", stock=True)
            model.assert_not_called()
        self.assertEqual(total, 160)


if __name__ == "__main__":
    unittest.main()
