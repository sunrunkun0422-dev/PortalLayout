import json
from pathlib import Path
import subprocess
import sys


def test_calibration_and_evaluation_keep_failures_and_fixed_salve(tmp_path):
    root = Path(__file__).resolve().parents[1]
    labels = [
        {'pano_id': 'one', 'house_id': 'h1', 'instances': [
            {'instance_id': 'd1', 'category': 'door', 'u_start': .9, 'u_end': .1}]},
        {'pano_id': 'two', 'house_id': 'h2', 'instances': []},
        {'pano_id': 'failed', 'house_id': 'h3', 'instances': []},
    ]
    label_file = tmp_path / 'labels.jsonl'
    label_file.write_text(''.join(json.dumps(x) + '\n' for x in labels))
    methods = ('A_initial', 'legacy', 'visual', 'visual_structure', 'visual_structure_geometry', 'full', 'C')
    for method in methods:
        output = []
        for label in labels:
            uid = label['pano_id']
            status = 'conversion_failed' if uid == 'failed' and method == 'C' else 'ok'
            row = {'pano_id': uid, 'status': status}
            if method == 'C':
                row['candidates'] = ([{'candidate_id': 'salve', 'u_start': .9, 'u_end': .1,
                                       'category': 'door', 'score': None}] if uid == 'one' else [])
                if uid == 'two':
                    row['status'] = 'no_candidates'
            else:
                row.update(checkpoint_sha256='weight-' + method,
                           probability=[.9 if i in (0, 1, 14, 15) and uid == 'one' else .01 for i in range(16)])
                if method != 'A_initial':
                    row.update(center_probability=[.01] * 16, width=[.1] * 16, offset=[0.] * 16)
            output.append(row)
        (tmp_path / (method + '.jsonl')).write_text(''.join(json.dumps(x) + '\n' for x in output))
    calibration = tmp_path / 'workpoints.json'
    cmd = [sys.executable, str(root / 'tools/evaluate_fused_openings_20261110.py'),
           '--labels', str(label_file), '--prediction-dir', str(tmp_path)]
    subprocess.run(cmd + ['--phase', 'calibration', '--output', str(calibration)], cwd=str(root), check=True)
    frozen = json.loads(calibration.read_text())
    assert frozen['common_images'] == 2
    assert frozen['coverage']['C']['conversion_failed'] == 1
    assert frozen['workpoints']['C'] is None
    threshold = frozen['workpoints']['full']['threshold']
    object_rows = []
    for label in labels:
        uid = label['pano_id']
        obj = ({'candidate_id': 'object', 'interval': {'u_start': .9, 'u_end': .1},
                'validity': {'geometry': True}, 'boundary_status': 'applied_unverified'} if uid == 'one' else None)
        object_rows.append({'pano_id': uid, 'status': 'ok' if obj else 'no_candidates',
                            'checkpoint_sha256': 'weight-full', 'threshold': threshold,
                            'center_threshold': threshold, 'objects': [obj] if obj else []})
    object_file = tmp_path / 'objects.jsonl'
    object_file.write_text(''.join(json.dumps(x) + '\n' for x in object_rows))
    evaluation = tmp_path / 'evaluation.json'
    subprocess.run(cmd + ['--phase', 'evaluation', '--workpoints', str(calibration),
                          '--object-predictions', str(object_file), '--output', str(evaluation)], cwd=str(root), check=True)
    report = json.loads(evaluation.read_text())
    assert report['results']['C']['0.5']['door_recall'] == 1.
    assert report['requested_images'] == 3 and report['common_images'] == 2
    assert report['object_stats']['refined_interval_metrics']['0.5']['door_recall'] == 1.
