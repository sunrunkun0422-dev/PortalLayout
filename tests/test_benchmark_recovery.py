"""Checks for the isolated PolyLayout OOM recovery worker."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from portallayout.evaluation import benchmark_recovery as memory
from portallayout.evaluation.benchmark_cases import PROJECT, save, signature


class TestRecovery(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (PROJECT.parent / "PolyLayout/pixloc/pixlib/models/base_optimizer.py").is_file():
            raise unittest.SkipTest("requires the sibling PolyLayout checkout")
        if not (PROJECT.parent / "MultiViewRoomLayout/mvrl").is_dir():
            raise unittest.SkipTest("requires the sibling MultiViewRoomLayout checkout")
        from experiments.polylayout_four_view.polylayout_backend import _deps
        _deps()
        from pixloc.pixlib.models.base_optimizer import BaseOptimizer
        cls.optimizer = BaseOptimizer

    def test_matches_released_normal_equations(self):
        stats = memory.verify_equations(torch, self.optimizer, "cpu")
        self.assertEqual((stats["inplace"], stats["tiled"]), (2, 2))

    def test_scoped_to_inference_and_scalar_residuals(self):
        original = self.optimizer.build_system
        with self.assertRaisesRegex(RuntimeError, "abort"):
            with memory.bounded_edges(torch, self.optimizer, threshold=0) as stats:
                for dimension in (1, 2):
                    j = torch.randn(2, 5000, dimension, 12)
                    w = torch.rand(2, 5000)
                    res = torch.randn(2, 5000, dimension)
                    copies = [x.clone() for x in (j, w, res)]
                    ref = self.optimizer.build_system(None, j, res, w)
                    with torch.inference_mode():
                        pred = self.optimizer.build_system(None, j, res, w)
                    torch.testing.assert_close(pred, ref, atol=0, rtol=0)
                    self.assertTrue(all(torch.equal(x, y) for x, y in zip(copies, (j, w, res))))
                self.assertEqual(stats["inplace"], 1)
                raise RuntimeError("abort")
        self.assertIs(self.optimizer.build_system, original)


class TestRecoveryMetadata(unittest.TestCase):
    def test_only_incomplete_matching_edge_oom(self):
        case = dict(dataset="zind", group="test", draw=0)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "joint.json"
            self.assertFalse(memory.eligible(path, case))
            err = path.with_suffix(".error.json")
            data = dict(task="zind/test/all/joint", error="base_optimizer.py torch.OutOfMemoryError")
            save(err, data)
            self.assertFalse(memory.eligible(path, case))
            data["error"] += " build_system_edge"
            save(err, data)
            self.assertTrue(memory.eligible(path, case))
            save(path, {})
            self.assertFalse(memory.eligible(path, case))

    def test_recovery_provenance_bound_to_prediction_and_original_failure(self):
        with TemporaryDirectory() as tmp, patch.object(memory, "UPSTREAM", Path(tmp) / "optimizer.py"):
            memory.UPSTREAM.write_text("# upstream fixture")
            path = Path(tmp) / "joint.json"
            error = path.with_suffix(".error.json")
            save(error, {"original": True})
            binding = dict(case="manifest", contract="poly", checksum="xyz",
                           recovery=dict(sources=memory.evidence(error)))
            saved = dict(**binding, recovery_sha256=signature(binding), kind="joint")
            memory.check_recovery(saved, path)
            with self.assertRaises(ValueError):
                memory.check_recovery(dict(saved, checksum="altered"), path)
            save(error, {"original": False})
            with self.assertRaises(ValueError):
                memory.check_recovery(saved, path)


if __name__ == "__main__":
    unittest.main()
