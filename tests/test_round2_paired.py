"""Fixture-only checks for matching room IDs, frozen labels and growing Poly results."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from portallayout.evaluation import round2_paired as scorer

bc = scorer.bc


class PairedStudy(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.uid = '0001/floor_01/complete_room_02'
        self.group = self.uid.rsplit('/', 1)[0]
        self.cameras = ['pano_7', 'pano_3', 'pano_0', 'pano_8']
        self.ref = dict(status='ok', xy=[[0, 0], [1, 0], [1, 1], [0, 1]],
                        height_m=2.5, floor_m=0.)
        self.pair = dict(view_ids=np.array(self.cameras),
                         polygon=np.array(self.ref['xy']+[[0, 0]]))
        for module, key, value in (
            (scorer, '_splits', {'test': [self.uid]}),
            (scorer, '_posed_counts', {self.uid: 7}),
            (scorer, '_frozen_room', self.pair),
            (scorer.benchmark_geometry, 'truth', {'complete_room_02': self.ref}),
        ):
            fixture = patch.object(module, key, return_value=value)
            fixture.start()
            self.addCleanup(fixture.stop)
        scorer._paired_truth.cache_clear()
        self.addCleanup(scorer._paired_truth.cache_clear)
        self.addCleanup(scorer._read_version.cache_clear)
        self.contract = dict(limit=None, seeds=[123])
        bc.save(self.root / 'predictions/contract.json', self.contract)
        self.dest = self.root / 'predictions/test_4' / (self.group + '.json')
        self.pred = dict(self.ref, choice='initial', base_ms=1.5, refine_ms=2.)
        predictions = {'Z3_123/A0': {self.uid: self.pred},
                       'Z5_123/A0': {self.uid: dict(status='invalid_polygon')}}
        self.run = dict(run=bc.signature(self.contract), ids={self.uid: self.cameras[:]},
                        predictions=predictions, checksum=bc.signature(predictions))
        bc.save(self.dest, self.run)
        self.args = self.root, 'test', '4', self.group

    def poly(self, replay=False):
        store = self.root / ('replay/poly' if replay else 'poly')
        contract = dict(context='single_room', layout_gt=False)
        room = dict(ids=self.cameras)
        bc.save(store / 'contract.json', contract)
        bc.save(store / 'inputs/test.json', {self.uid: room})
        scorer.round2_poly.commit(store, 'test', self.uid, 4, room, bc.signature(contract), self.pred)
        return store

    def test_columns_failure_and_partial_publication(self):
        good, failed, poly = scorer.score_group(*self.args)
        self.assertEqual((good['model'], good['arm'], good['seed']), ('Z3', 'A0', 123))
        self.assertEqual((good['available'], good['views'], good['draw']), (7, '4', 0))
        self.assertEqual((good['choice'], good['base_ms'], good['refine_ms']), ('initial', 1.5, 2.))
        self.assertEqual((good['iou2d'], good['iou3d'], good['wall_offset_m']), (1., 1., 0.))
        self.assertEqual(failed['status'], 'invalid_polygon')
        self.assertEqual(poly['status'], 'pending')
        self.assertIsNone(failed['iou2d'])
        self.assertIsNone(poly['iou2d'])
        self.poly()
        updated, = scorer.score_poly_rooms(*self.args)
        self.assertEqual((updated['model'], updated['arm'], updated['seed']), ('Poly', 'room', 0))
        self.assertEqual(updated['iou2d'], 1.)

    def test_replay_and_inconsistent_aggregate(self):
        replay = self.poly(replay=True)
        bc.save(replay / 'test_4.json', {self.uid: self.pred})
        replayed, = scorer.score_poly_rooms(*self.args)
        self.assertEqual(replayed['iou2d'], 1.)
        store = self.poly()
        bc.save(store / 'test_4.json', {self.uid: dict(self.pred, height_m=2.)})
        with self.assertRaisesRegex(ValueError, 'Unverified'):
            scorer.score_group(*self.args)

    def test_tamper_detection(self):
        for key in ('checksum', 'run', 'ids'):
            value = {self.uid: self.cameras[::-1]} if key == 'ids' else 'tampered'
            bc.save(self.dest, dict(self.run, **{key: value}))
            with self.subTest(key=key), self.assertRaises(ValueError):
                scorer.score_group(*self.args)
        bc.save(self.dest, self.run)
        store = self.poly()
        path = scorer.round2_poly.checkpoint(store, 'test', self.uid, 4)
        bc.save(path, dict(bc.read(path), checksum='tampered'))
        with self.assertRaisesRegex(ValueError, 'Changed room'):
            scorer.score_poly_rooms(*self.args)
        bc.save(store / 'inputs/test.json', {self.uid: dict(ids=self.cameras[::-1])})
        with self.assertRaisesRegex(ValueError, 'Different PolyLayout views'):
            scorer.score_group(*self.args)

    def test_gt_disagrees_with_previous_round(self):
        self.pair['polygon'][1, 0] = 2
        with self.assertRaisesRegex(ValueError, 'Different metric labels'):
            scorer.score_group(*self.args)

    def test_stanford_archived_baselines_and_camera_order(self):
        uid, group = 'area_1:office_1', 'area_1'
        pair = ['a', 'b']
        case = bc.make_case('stanford', group, {uid: [dict(uid=v) for v in pair]}, 1)
        bc.save(self.root / 'inputs/stanford/area_1/two_1.json', case)
        for kind, engine in [('portal', 'portal'), ('stock', 'poly')]:
            spec = dict(engine=engine)
            bc.save(self.root / f'{engine}_contract.json', spec)
            preds = ({s: dict(C={uid: self.ref}) for s in bc.SEEDS}
                     if kind == 'portal' else {uid: self.ref})
            bc.save(scorer.benchmark_runner.checkpoint(self.root, case, kind),
                    dict(contract=bc.signature(spec), case=bc.signature(case),
                         predictions=preds, checksum=bc.signature(preds)))
        with patch.object(bc, 'DEFAULT_ROOT', self.root):
            out = scorer.stanford_baselines(group, {uid: pair})
            self.assertEqual(out['C', 'C1', 123][uid], self.ref)
            self.assertEqual(out['Poly', 'stock', 0][uid], self.ref)
            self.assertEqual(len(out), 4)
            with self.assertRaisesRegex(ValueError, 'Different pair'):
                scorer.stanford_baselines(group, {uid: pair[::-1]})


if __name__ == '__main__':
    unittest.main()
