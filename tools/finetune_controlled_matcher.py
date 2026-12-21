"""Fine tune a weakly pretrained matcher on reviewed fit houses, using predicted candidates."""
import argparse
from pathlib import Path

from portallayout.opening_benchmark.io import read_json, read_jsonl
from portallayout.opening_benchmark.matcher_training import train_common_matcher
from portallayout.utils.room_feature_cache import content_hash


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('pairs','labels','auxiliary-predictions','cache-index','protocol','auxiliary-checkpoint',
                 'initialization','predictions','output'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--sampling', type=Path, help='fit review pack sampling.json for stratified sampling')
    p.add_argument('--steps', type=int, default=200)
    p.add_argument('--seed', type=int, default=123)
    p.add_argument('--device', default='cpu')
    p.add_argument('--resume', action='store_true')
    a = p.parse_args()
    preds = read_jsonl(a.predictions)
    methods = {r['source_method'] for r in preds}
    if len(methods) != 1:
        raise ValueError('expected one controlled candidate stream')
    pairs = read_jsonl(a.pairs)
    protocol = read_json(a.protocol)
    if 'audit' in protocol and 'test_candidate' not in protocol:
        protocol = dict(protocol, test_candidate=protocol['audit'])
    if a.sampling:
        sample = read_json(a.sampling)
        if sample.get('role') != 'development_fit_only':
            raise ValueError('sampling strata must belong to the fit review pack')
        tags = {}
        for group, ids in sample['groups'].items():
            for uid in ids:
                if uid in tags:
                    raise ValueError('duplicate stratum membership')
                tags[uid] = group
        if not set(tags) <= {p['pair_id'] for p in pairs if p['house_id'] in protocol['fit']}:
            raise ValueError('sampling manifest and fit pairs differ')
        pairs = [dict(p, sampling_stratum=tags.get(p['pair_id'], 'unstratified')) for p in pairs]
    train_common_matcher(pairs, read_jsonl(a.labels), {methods.pop():preds},
        read_jsonl(a.auxiliary_predictions), read_json(a.cache_index), a.cache_index.parent,
        protocol, a.auxiliary_checkpoint, a.output, steps=a.steps, seed=a.seed,
        device=a.device, resume=a.resume, initialization=a.initialization, controlled_sources=True,
        diagnostic_allow_unverified=True, artifact_hashes={'trainer_sha256':content_hash(
            Path(__file__).resolve().parents[1]/'portallayout/opening_benchmark/matcher_training.py')})


if __name__ == '__main__':
    main()
