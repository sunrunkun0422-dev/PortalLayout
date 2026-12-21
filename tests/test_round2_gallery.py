"""Room indexing, provenance and ranking for the standalone round-two viewer."""
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from portallayout.evaluation import round2_gallery as gallery
from portallayout.evaluation import round2_paired as source


def data(html):
    return json.loads(html.split('id="payload">')[1].split("</script>")[0])


def row(model, arm, seed=123, status="ok", iou=.75):
    return dict(group="area_1", uid="area_1:room", model=model, arm=arm,
                seed=seed, status=status, iou2d=iou)


def shape(x):
    return dict(xy=[[x, 0], [x, 1], [2, 1], [2, 0]])


class Gallery(unittest.TestCase):
    def test_stanford_sources_and_pending_snapshot(self):
        uid = "area_1:room"
        ids = {uid: ["v2", "</script><script>"]}
        rows = [row("Z3", "A4"), row("Z5", "A7", status="no_valid_candidate", iou=None),
                row("C", "C1"), row("Poly", "stock", 0), row("Poly", "room", 0, "pending", None)]
        historical = {("C", "C1", 123): {uid: shape(.0002)}, ("Poly", "stock", 0): {uid: shape(-.3)}}
        with TemporaryDirectory() as folder:
            root = Path(folder)
            gallery.bc.save(root / "predictions/stanford_2/area_1.json",
                            dict(ids=ids, predictions={"Z3_123/A4": {uid: shape(.2512)}}))
            with patch.object(source, "paired_truth", return_value={uid: shape(0.)}), \
                    patch.object(source, "stanford_baselines", return_value=historical), \
                    patch.object(source, "poly_rooms") as live:
                gallery.render(root, root / "out", {"stanford_2": rows, "floors": [rows[0]]})
                live.assert_not_called()
            page = (root / "out/index.html").read_text()
        self.assertNotIn(ids[uid][1] + '"', page)
        obj = data(page)
        self.assertEqual(list(obj), ["stanford_2"])
        record, = obj["stanford_2"]
        self.assertEqual(record["ids"], ids[uid])
        self.assertEqual(len(record["shapes"]), 3)
        methods = record["methods"]
        self.assertEqual(methods["Z5/A7"]["123"], "no_valid_candidate")
        self.assertEqual(methods["Poly/room"]["0"], "pending")
        self.assertEqual(methods["C/C1"]["123"][1], record["gt"])
        self.assertEqual(record["shapes"][methods["Z3/A4"]["123"][1]][0], 251)
        self.assertEqual(record["shapes"][methods["Poly/stock"]["0"][1]][0], -300)

    def test_test_four_uses_validated_poly_reader(self):
        group = "0010/floor_01"
        uid = group + "/complete_room_01"
        ids = {uid: ["pano_3", "pano_2", "pano_1", "pano_4"]}
        rows = [dict(row("Poly", "room", 0), group=group, uid=uid)]
        with TemporaryDirectory() as folder:
            root = Path(folder)
            gallery.bc.save(root / "predictions/test_4/0010/floor_01.json", dict(ids=ids, predictions={}))
            with patch.object(source, "paired_truth", return_value={uid: shape(0.)}), \
                    patch.object(source, "poly_rooms", return_value={uid: shape(-1.)}) as replay:
                record, = gallery._panel(root, "test_4", rows)
                replay.assert_called_once_with(root, "test", 4, ids)
        self.assertEqual(record["shapes"][record["methods"]["Poly/room"][0][1]][0], -1000)

    def test_waiting_for_first_complete_group(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            gallery.render(root, root, {"test_4": []})
            self.assertEqual(data((root / "index.html").read_text()), {})

    @unittest.skipUnless(shutil.which("node"), "JavaScript runtime unavailable")
    def test_display_seed_never_selects_the_best_room(self):
        test = """
        const assert=require('assert');
        function room(uid,x,y,z){
          return {uid,methods:{"Z3/A4":{123:[x,0],3407:[y,1],2026:z===null?"failed":[z,2]},
                              "Poly/room":{0:[.6,0]}}};
        }
        const ranked=rank([room("bad",.95,.1,.3),room("missing",1,1,null),room("good",.4,.9,.95)],
                          "Z3/A4","Poly/room");
        assert.deepStrictEqual(ranked.map(r=>r.room.uid),["good","bad","missing"]);
        assert.strictEqual(ranked[2].d,null);
        assert.strictEqual(record(ranked[0].room,"Z3/A4",3407)[1],1);
        assert.strictEqual(record(ranked[0].room,"Poly/room",3407)[0],.6);
        assert.strictEqual(mean(ranked[0].room,"Z5/A7"),null);
        """
        subprocess.run(["node", "-e", gallery._SCORES + test], check=True)
        subprocess.run(["node", "--check"], input=gallery._SCORES + gallery._UI, text=True, check=True)
