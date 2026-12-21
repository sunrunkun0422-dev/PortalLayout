"""CPU-only contract tests for the paired frozen layout runner."""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from portallayout.evaluation import benchmark_portal as portal


def frontend_batch(views, device):
    assert len(views) == 4 and device == "cpu"
    assert all(set(v) == {"id", "image_path", "center", "rotation", "camera_height_m"} for v in views)
    return [dict(center=v["center"], rays=portal.frontend.world_rays(256, v["rotation"]),
                 enclosed=np.ones(256), extended=np.ones(256)*2, ceiling_m=2.7,
                 opening_probability=np.zeros(256), raw_intervals=[]) for v in views]


def sample(n):
    return dict(centers=np.array([[i, 0.] for i in range(n)]),
                rays=np.stack([portal.frontend.world_rays(256, 0)]*n),
                near=np.ones((n, 256)), far=np.ones((n, 256))*2, prob=np.zeros((n, 256)),
                opening_mask=np.zeros((n, 256), dtype=bool), ceiling=np.full(n, 2.7))


def ok(x):
    return dict(status="ok", height_m=2.4, polygon=[[0., 0.], [x, 0.], [0., 1.]])


class TestBenchmarkPortal(unittest.TestCase):
    def test_duplicated_short_ids_are_matched_by_location(self):
        primary = dict(centers=[0., 0.])
        secondary = dict(centers=[1., 0.])
        prior = {"pano_5": primary, "partial_room_12/pano_5": secondary}
        self.assertIs(portal._lookup(prior, "pano_5", dict(center=[1., 0.])), secondary)
        self.assertIs(portal._lookup(prior, "pano_5", dict(center=[0., 0.])), primary)
        self.assertIsNone(portal._lookup(prior, "pano_5", dict(center=[5., 0.])))
        self.assertIsNone(portal._lookup(prior, "pano_6", dict(center=[0., 0.])))

    def test_public_arrays_only_and_changed_archive_rejected(self):
        with TemporaryDirectory() as name, patch.object(portal, "FROZEN", Path(name)):
            uid = "test/room"
            path = Path(name) / "all" / (uid + ".npz")
            path.parent.mkdir(parents=True)
            # An object array would raise on access with allow_pickle=False.
            np.savez(path, view_ids=["a", "b"], gt=np.array([None], dtype=object), **sample(2))
            spec = {uid: dict(status="ok", views=["a", "b"], sha256=portal.digest(path))}
            with patch.object(portal, "_archive_index", return_value=spec):
                cached = portal._archive(uid, "test-signature")
                self.assertEqual(set(cached["a"]), set(portal.PUBLIC))
                self.assertEqual(set(cached), {"a", "b"})
                path.write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "Changed frozen"):
                    portal._archive(uid, "another-signature")

    def test_batch_padding_and_shared_cache_across_view_budgets(self):
        with TemporaryDirectory() as name, patch.object(portal, "ZIND", Path(name)), \
                patch.object(portal, "_contract", return_value=({"height_m": 1.4}, "test")), \
                patch.object(portal, "_archive", return_value={}), \
                patch.object(portal.frontend, "predict", side_effect=frontend_batch) as forward:
            views = []
            for i in range(3):
                image = Path(name) / ("rgb%d" % i)
                image.write_bytes(bytes([i]))
                views.append(dict(observation_id=str(i), pano="pano_%d" % i, center=[i, 0],
                                  rotation=0., camera_height_m=1.5, rgb_path=image.name,
                                  sha256=hashlib.sha256(bytes([i])).hexdigest()))
            case = dict(dataset="zind", group="test/floor", rooms={"r": views, "empty": []})
            first = portal._observations(case, Path(name), "cpu")
            self.assertEqual(set(first), {"r"})
            self.assertEqual(first["r"]["centers"].shape, (3, 2))
            case["rooms"]["r"] = [views[2], views[0]]
            second = portal._observations(case, Path(name), "cpu")
            np.testing.assert_equal(second["r"]["centers"][:, 0], [2, 0])
            self.assertEqual(forward.call_count, 1)
            case["rooms"]["r"][0]["rotation"] = 90.
            portal._observations(case, Path(name), "cpu")
            self.assertEqual(forward.call_count, 2)
            case["rooms"]["r"][0]["sha256"] = "wrong"
            with self.assertRaisesRegex(ValueError, "Changed panorama"):
                portal._observations(case, Path(name), "cpu")

    def test_single_is_far_star_and_never_a_second_view(self):
        case = dict(dataset="zind", rooms={"one": [{}], "zero": []})
        with patch.object(portal, "_contract", return_value=({"height_m": 1.4}, "test")), \
                patch.object(portal, "_observations", return_value={"one": sample(1)}), \
                patch.object(portal, "_model") as model:
            result = portal.run(case, Path("."), "cpu", 1)
            singles = portal.singles(case, Path("."), "cpu")
            model.assert_not_called()
        self.assertEqual(set(result), {"123", "3407", "2026"})
        self.assertEqual(set(singles), {"one"})
        for row in result.values():
            self.assertEqual(row["B"], singles)
            self.assertEqual(row["C"], singles)
        np.testing.assert_allclose(np.linalg.norm(singles["one"]["xy"], axis=1), 2.)

    def test_stanford_height_reflection_and_both_arms(self):
        case = dict(dataset="stanford", rooms={"a": [{"center_xyz_m": [0., 0., z]}
                                                    for z in (3., 4., 5.)]})
        spec = dict(height_m=1.5, votes=1)
        fit = ({"base": ok(1.), "adaptive": ok(2.)}, None, {}, {})
        with patch.object(portal, "_contract", return_value=(spec, "test")), \
                patch.object(portal, "_observations", return_value={"a": sample(3)}), \
                patch.object(portal, "_model"), \
                patch("tools.score_spatial_rooms.infer", return_value={"a": np.ones((3, 256))}), \
                patch.object(portal.verify, "variants", return_value=fit) as variants:
            result = portal.run(case, Path("."), "cpu", 1)
        self.assertEqual(variants.call_count, 3)
        for row in result.values():
            self.assertEqual(row["B"]["a"]["floor_m"], 2.5)
            self.assertEqual(row["B"]["a"]["xy"][1], [-1., 0.])
            self.assertEqual(row["C"]["a"]["xy"][1], [-2., 0.])

    def test_verification_failure_retains_base(self):
        job = ("123", "a", sample(2), np.ones((2, 256)), 1, False, 0.)
        with patch.object(portal.verify, "variants", side_effect=ValueError("bad geometry")), \
                patch.object(portal.verify.geometry, "solve", return_value=ok(1.)):
            _, _, out = portal._fit(job)
        self.assertEqual(out["B"]["status"], "ok")
        self.assertEqual(out["C"], dict(status="verification_failed", reason="bad geometry"))
