from tools.evaluate_controlled_geometry import pair_truth, score_pair, summarize, unique_overlaps


def test_geometry_links_follow_public_image_order_and_require_confirmed_membership():
    pair = dict(pair_id='p', pano_a='image1', pano_b='image2')
    floor = dict(pair_id='floor-p', physical_portal_label='shared', same_room_gt=False,
                 supervision_masks={'room_membership': True}, relation_scope='different_complete',
                 evidence=None, ambiguous_portal_links=0, portal_correspondences=[dict(
                     type='door', source_interface_a='f2', source_interface_b='f1',
                     side_relation='opposite_side', physical_interface_uid='shared')])

    def orient():
        return pair_truth(pair, floor, 'image2', {'f2': 'door2'}, {'f1': 'door1'})

    actual = orient()
    assert actual['label'] == 'positive'
    assert (actual['links'][0]['instance_a'], actual['links'][0]['instance_b']) == ('door1', 'door2')
    floor['supervision_masks']['room_membership'] = False
    assert orient()['label'] == 'room_unconfirmed'
    floor['supervision_masks']['room_membership'] = True
    floor.update(physical_portal_label='no_shared', portal_correspondences=[])
    assert orient()['label'] == 'unknown'
    floor['evidence'] = {'certificate': 'separation'}
    assert orient()['label'] == 'negative'


def test_entry_requires_same_link_and_missing_sources_stay_out_of_denominators():
    truth = dict(pair_id='p', stratum='sample', label='positive', pano_a='a', pano_b='b',
                 links=[dict(instance_a='a1', instance_b='b1'), dict(instance_a='a2', instance_b='b2')])
    inputs = {p: dict(status='ok', candidates=[dict(candidate_id=p)]) for p in ('a', 'b')}
    cross = score_pair(truth, {'a': {'a1': ['a']}, 'b': {'b2': ['b']}}, inputs, {'status': 'no_match'})
    assert cross['side_a'] and cross['side_b'] and not cross['entry']
    maps = {'a': {'a1': ['a']}, 'b': {'b1': ['b']}}
    hit = score_pair(truth, maps, inputs, dict(status='accepted', candidate_a='a', candidate_b='b'))
    failed = score_pair(truth, maps, inputs, dict(status='inference_failed'))
    inputs['b'] = dict(status='no_candidates', candidates=[])
    empty = score_pair(truth, {'a': maps['a'], 'b': {}}, inputs, dict(status='no_candidates'))
    inputs['b'] = dict(status='conversion_failed', candidates=[])
    unavailable = score_pair(truth, {}, inputs, dict(status='inference_failed'))
    stats = summarize([cross, hit, failed, empty, unavailable])
    assert stats['entry'] == {'n': 2, 'd': 4, 'rate': .5}
    mutual = stats['ranking']['mutual']
    assert mutual['conditional'] == {'n': 1, 'd': 1, 'rate': 1.}
    assert mutual['end_to_end'] == {'n': 1, 'd': 3, 'rate': 1/3}
    assert stats['accepted_on_certified_negative']['rate'] is None


def test_duplicate_candidates_on_same_door_and_ambiguous_candidate():
    gt = [dict(instance_id='door1', u_start=.875, u_end=.125),
          dict(instance_id='door2', u_start=.125, u_end=.375)]
    pred = [dict(candidate_id='first', u_start=.875, u_end=.125),
            dict(candidate_id='second', u_start=.9375, u_end=.125),
            dict(candidate_id='both', u_start=.875, u_end=.375)]
    assert unique_overlaps(gt, pred, .5) == {'door1': ['first', 'second']}
