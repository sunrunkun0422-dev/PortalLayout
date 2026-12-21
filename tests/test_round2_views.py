import unittest
from unittest.mock import patch

from portallayout.evaluation import round2_views as views


class ViewEffectsTest(unittest.TestCase):
    @staticmethod
    def scores(ids,x,p):
        methods={m:{u:{"iou2d":x} for u in ids} for m in ("Z3/A0","Z3/A4","Z3/A7","Z5/A0","Z5/A4","Z5/A7")}
        methods["Poly/room"]={u:{"iou2d":p} for u in ids}
        return methods,{u:{"group":u,"available":4} for u in ids}

    def test_equally_paired_effect_against_poly(self):
        ids=["h/f/r", "g/f/r"]
        a,b=self.scores(ids,.9,.75),self.scores(ids,.7,.65)
        with patch.object(views,"read_scores",side_effect=[a,b]):
            rows=views.evaluate(None,"zind","test_4_room","test_2_room")
        r=next(x for x in rows if x["method"]=="Z3/A7" and x["quantity"]=="added_views_minus_Poly/room")
        self.assertAlmostEqual(r["delta"],.1)
        self.assertEqual(r["valid"],2)
        self.assertIsNone(r["left"])

    def test_different_rooms_are_not_treated_as_an_added_view_effect(self):
        a,b=self.scores(["h/f/r"],.9,.7),self.scores(["g/f/r"],.7,.65)
        with patch.object(views,"read_scores",side_effect=[a,b]):
            with self.assertRaises((ValueError,RuntimeError)):
                views.evaluate(None,"zind","test_4_room","test_2_room")
