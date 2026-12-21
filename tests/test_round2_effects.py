"""Reporting must preserve matched seeds even when one method is deterministic."""
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import TemporaryDirectory

from portallayout.evaluation import round2_effects as ef


class EffectsTests(unittest.TestCase):
    def test_paired_coverage(self):
        all_seeds={123:.8,3407:.7,2026:.6}
        data={"a":{"Z3/A4":all_seeds,"Poly/room":{0:.5}},
              "b":{"Z3/A4":{123:.8,3407:.7},"Poly/room":{0:.6}},
              "c":{"Z3/A4":all_seeds}}
        r=ef.distribution(data,"Z3/A4","Poly/room")
        self.assertEqual(r["valid"],1)
        self.assertAlmostEqual(r["mean"],.2)
        self.assertAlmostEqual(r["seed_123"],.3)
        self.assertAlmostEqual(r["seed_2026"],.1)
        self.assertEqual(r["worst"],"a")

    def test_missing_model_does_not_emit_a_zero(self):
        self.assertIsNone(ef.distribution({"a":{}},"Z3/A4","Poly/room"))

    def test_effect_figure(self):
        with TemporaryDirectory() as output:
            r=dict(scope="test_4_room",contrast="Z3/A7 - Z3/A0",
                   low=-.003,high=.009,mean=.002,wins=1,losses=2)
            ef.plot(Path(output),[r])
            tree=ET.parse(Path(output)/"effects.svg")
            text="".join(tree.getroot().itertext())
            self.assertIn("+0.200",text)
            self.assertIn("[-0.300, +0.900]",text)
