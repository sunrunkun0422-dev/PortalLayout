import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from portallayout.evaluation import wall_inference as inference


class WallInferenceTests(unittest.TestCase):
    def test_cpu_depth_round_trip_and_reuse(self):
        contract = dict(ids={"b": ["1", "2"], "a": ["3", "4"]}, limit=2)
        values = np.arange(1024, dtype=np.float32).reshape(2, 2, 256) + 1
        predict = Mock(return_value=values)
        with tempfile.TemporaryDirectory() as folder:
            args = (Path(folder), "selection_2", contract, predict)
            path, _, record = inference._persist(*args)
            with np.load(path, allow_pickle=False) as saved:
                for i, uid in enumerate(contract["ids"]):
                    np.testing.assert_array_equal(saved[uid], values[i])
            self.assertEqual(inference._persist(*args)[2], record)
            with self.assertRaisesRegex(ValueError, "contract"):
                inference._persist(Path(folder), "selection_2", dict(contract, limit=None), predict)
            predict.assert_called_once_with()

    def test_preview_checkpoint_excluded_from_full_evaluation(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            folder = root / "Z0_123"
            folder.mkdir()
            (folder / "best.pt").write_bytes(b"preview")
            (root / "manifest.json").write_text("{}")
            base = dict(arm="Z0", seed=123, epochs=1)
            io = inference.inputs
            io.save(folder / "complete.json", dict(base, sha256=io.digest(folder / "best.pt")))
            io.save(folder / "contract.json", dict(base, limit=8, n_val=8, sources={},
                                                   manifest=io.digest(root / "manifest.json")))
            with patch.object(io.old, "ROOT", root):
                self.assertEqual(inference._checkpoint(root, "Z0", 123, 8)[0], folder)
                for limit in (None, 9):
                    with self.assertRaisesRegex(ValueError, "Preview checkpoint"):
                        inference._checkpoint(root, "Z0", 123, limit)


if __name__ == "__main__":
    unittest.main()
