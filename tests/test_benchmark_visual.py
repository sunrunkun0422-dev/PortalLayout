"""The self-contained layout viewer must retain misses, repeated trials and true room IDs."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from xml.etree import ElementTree

from portallayout.evaluation.benchmark_visual import METHODS, _pack, render


def square(x):
    return dict(status="ok", xy=[[x, 0], [x+1, 0], [x+1, 1], [x, 1]])


def floor():
    gt = {"r_01": square(0), "r_02": square(2), "r_03": square(4)}
    pred = {"r_01": dict(gt["r_01"], iou2d=1.), "r_02": dict(status="missing"),
            "r_03": dict(status="no_view")}
    return dict(dataset="zind", group="0071/floor_02", gt=gt,
                counts=dict(r_01=4, r_02=1, r_03=0), draws={
                    "1": {"C2": {"123": pred, "3407": pred}, "A1": {"poly": pred}},
                    "2": {"A1": {"poly": {"r_01": dict(status="invalid_geometry")}}}})


class TestVisual(unittest.TestCase):
    def test_full_union_denominator_and_failure_reasons(self):
        panel = _pack(floor())
        full = panel["draws"]["1"]["C2"]["123"]
        self.assertAlmostEqual(full["floor"], 1./3.)
        self.assertEqual([r[2] for r in full["rows"]], ["", "缺失", "无机位"])
        self.assertEqual(panel["draws"]["2"]["A1"]["poly"]["rows"][0][2], "失败")
        self.assertEqual(len(panel["shapes"]), 3)
        self.assertNotIn("A3", panel["draws"]["1"])

    def test_both_datasets_and_standalone_svg(self):
        room = "area_3:office_1"
        area = dict(dataset="stanford", group="area_3", counts={room: 2}, gt={room: square(2)},
                    draws={"1": {"B1": {"123": {room: dict(square(2), iou2d=1.)}}}})
        with TemporaryDirectory() as name:
            root = Path(name)
            render(root, [area, floor()])
            files = list((root / "plans").glob("*.svg"))
            self.assertEqual([p.name for p in files], ["0071_floor_02.svg"])
            doc = ElementTree.parse(files[0])
            self.assertEqual({e.attrib["id"] for e in doc.iter() if "id" in e.attrib}, set(METHODS))
            text = "".join(doc.getroot().itertext())
            self.assertIn("33.33%", text)
            self.assertIn("未运行", text)
            self.assertIn("共享", text)
            html = (root / "index.html").read_text()
            data = json.loads(html.split('id="payload">')[1].split("</script>")[0])
            zind, stanford = data["panels"]
            self.assertEqual(zind["group"], "0071/floor_02")
            self.assertEqual(stanford["rooms"], [room])
            self.assertIsNone(stanford["draws"]["1"]["B1"]["123"]["floor"])
            self.assertNotIn("<script src=", html)

    def test_no_room_may_appear_outside_the_input(self):
        panel = floor()
        panel["draws"]["1"]["C2"]["123"]["r_03"] = square(4)
        with self.assertRaisesRegex(ValueError, "zero-camera"):
            _pack(panel)
        panel = floor()
        panel["draws"]["1"]["C2"]["123"]["random"] = square(5)
        with self.assertRaisesRegex(ValueError, "Unexpected predicted room"):
            _pack(panel)
