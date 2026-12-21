import numpy as np
import pytest

from tools.plot_p2_oracle_figures import (
    DEPEN, GAIN, GT, MID, MODES, STRICT, aligned_rooms, empirical_curve,
    house_ci, mask_overlap, validation_results,
)


def test_measured_steps_keep_threshold_ties_and_nonpositive_rooms():
    values = np.array([-.1, 0, .5, .5, 1, 2])
    houses = ['a', 'a', 'a', 'b', 'c', 'c']
    c = empirical_curve(values, houses, [.25, .5, 1., 3.])
    assert c.denominator == 6
    assert c.thresholds.tolist() == [0, .25, .5, 1, 2, 3]
    assert c.counts.tolist() == [4, 4, 4, 2, 1, 0]
    np.testing.assert_allclose(c.ci95[2], house_ci(houses, (values >= .5) * 100)['ci95'])


def room_rows():
    # Two GT-visible rooms, a GT-empty false positive, and one empty/empty union.
    gt_counts = (4, 3, 0, 0)
    measured = {
        GT: (gt_counts, ('1', '1', '', ''), (1., .5, 0., 0.)),
        STRICT: ((1, 0, 0, 0), ('0', '0', '', ''), (.25, 0., 0., 0.)),
        MID: ((1, 0, 0, 0), ('.25', '0', '', ''), (.25, 0., 0., 0.)),
        DEPEN: ((2, 0, 1, 0), ('.5', '0', '0', ''), (.75, 0., -.25, 0.)),
    }
    rows = []
    for mode in MODES:
        counts, masks, gains = measured[mode]
        for i in (range(4) if mode == GT else reversed(range(4))):
            house = ('a', 'a', 'b', 'b')[i]
            rows.append(dict(comparison=mode, sample_id=f'{house}/{i}', house=house,
                             status='ok', partial_sample='False' if mode in (GT, STRICT) else '',
                             eligible_neighbors='1', sampled_neighbors='1', columns='10', portal_types='door',
                             vis_columns=str(counts[i]), vis_column_pct=str(counts[i] * 10),
                             gt_vis_column_pct=str(gt_counts[i] * 10), vis_mask_iou_to_gt=masks[i],
                             Baseline__iou_pct='80', **{'Oracle-PortalVis__iou_pct': str(80 + gains[i])}))
    return rows


@pytest.mark.parametrize('field,value,message', [
    ('sample_id', 'other/0', 'room IDs differ'), ('house', 'other', 'house'),
    ('Baseline__iou_pct', '81', 'baseline'), ('gt_vis_column_pct', '40', 'GT visibility'),
    ('sampled_neighbors', '0', 'incomplete'),
])
def test_room_pairing_rejects_mismatched_measurements(field, value, message):
    rows = room_rows()
    next(r for r in rows if r['comparison'] == DEPEN and r['sample_id'] == 'b/2')[field] = value
    with pytest.raises(ValueError, match=message):
        aligned_rooms(rows)


def test_nonempty_union_requires_measured_overlap():
    row = dict(sample_id='b/0', vis_columns='0', vis_mask_iou_to_gt='')
    assert np.isnan(mask_overlap(row, False))
    with pytest.raises(ValueError, match='mask IoU/union'):
        mask_overlap(row, True)


def test_gt_mask_denominator_and_pairs_with_regressions():
    groups = aligned_rooms(room_rows())
    houses = [r['house'] for r in groups[GT]]
    gains = {m: np.array([float(r['Oracle-PortalVis__iou_pct']) - 80 for r in rows])
             for m, rows in groups.items()}
    all_modes = {m: {'rooms': {'portal_iou_gain': house_ci(houses, g)}} for m, g in gains.items()}
    all_modes[DEPEN]['vs_pred_strict'] = {GAIN: house_ci(houses, gains[DEPEN] - gains[STRICT])}
    summary = {'groups': {'all': all_modes},
               'depenetrated_vs_mid': {GAIN: house_ci(houses, gains[DEPEN] - gains[MID])}}
    result = validation_results(groups, summary)
    assert (result.masks[DEPEN].count_at(.5), result.masks[DEPEN].denominator) == (1, 2)
    assert (result.gains[DEPEN].count_at(0), result.gains[DEPEN].denominator) == (1, 4)
    change = result.changes[STRICT]
    assert (change['wins'], change['ties'], change['losses']) == (1, 2, 1)
    assert change['gain']['mean'] == pytest.approx((.5 - .25) / 4)
