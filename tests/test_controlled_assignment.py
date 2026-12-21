from tools.diagnose_controlled_assignment import summarize, trace_decision


def test_no_match_in_one_direction_and_no_bin_counterfactual():
    row = dict(status='no_match', assignment=dict(ids_a=['door'], ids_b=['other', 'target'],
        scores=[[.1, .9]], conditional_ab=[[.1, .3, .6]], conditional_ba=[[.4, .6], [.8, .2]]))
    result = trace_decision(row, [('door', 'target')])
    assert result['target_ranks'] == [1]
    assert result['target_directions'] == [['bin', 'target']]
    assert result['selected'] is None
    assert result['ablated'] == ('door', 'target')
    positive = dict(result, targets=[['door', 'target']], label='positive', real_cells=2)
    negative = dict(result, targets=[], label='negative', real_cells=2)
    stats = summarize([positive, negative])
    assert stats['gained'] == stats['negative_ablated_accepted'] == 1
    assert stats['negative_accepted'] == 0


def test_mutual_competitor_can_outrank_linked_target():
    row = dict(status='accepted', candidate_a='a1', candidate_b='b1', mutual_match_count=2,
               assignment=dict(ids_a=['a0', 'a1'], ids_b=['b0', 'b1'], scores=[[1, 0], [0, 2]],
                               conditional_ab=[[.6, .1, .3], [.1, .8, .1]],
                               conditional_ba=[[.6, .1, .3], [.1, .8, .1]]))
    result = trace_decision(row, [('a0', 'b0')])
    assert result['mutual_target'] and result['target_ranks'] == [2]
    assert result['selected'] == result['ablated'] == ('a1', 'b1')
