"""Import development review exports and prepare the next prediction-blind review step."""
import argparse
from pathlib import Path

from portallayout.opening_benchmark.data import apply_review
from portallayout.opening_benchmark.io import read_jsonl, write_jsonl
from portallayout.opening_benchmark.pair_labels import apply_pair_review, pair_review_template
from portallayout.opening_benchmark.pair_review import make_pair_review_package
from portallayout.utils.room_feature_cache import write_json_atomic, content_hash


def by_identity(reviews, expected, key):
    table = {v[key]:v for v in reviews}
    if len(table) != len(reviews) or set(table) - expected:
        raise ValueError('duplicate or foreign review identity')
    return table


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('review','raw-root','view-reviews','output'):
        p.add_argument('--'+name, required=True, type=Path)
    p.add_argument('--pair-reviews', type=Path)
    a = p.parse_args()
    pairs = read_jsonl(a.review/'pairs.jsonl')
    views = read_jsonl(a.review/'labels.raw.jsonl')
    table = by_identity(read_jsonl(a.view_reviews), {v['pano_id'] for v in views}, 'pano_id')
    if not table:
        raise ValueError('empty single-view review')
    views = [apply_review(v,table[v['pano_id']]) if v['pano_id'] in table else v for v in views]
    templates = pair_review_template(pairs,views)
    pair_table = by_identity(read_jsonl(a.pair_reviews), {p['pair_id'] for p in pairs}, 'pair_id') if a.pair_reviews else {}
    lookup = {v['pano_id']:v for v in views}
    final = [apply_pair_review(p,pair_table[p['pair_id']],lookup) if p['pair_id'] in pair_table else p for p in templates]
    a.output.mkdir(parents=True, exist_ok=False)
    write_jsonl(a.output/'views.jsonl',views)
    write_jsonl(a.output/'pairs.jsonl',final)
    if not a.pair_reviews:
        make_pair_review_package(pairs,views,a.raw_root,a.output/'pair_review')
    write_json_atomic(a.output/'receipt.json',dict(view_reviews_sha256=content_hash(a.view_reviews),
        pair_reviews_sha256=content_hash(a.pair_reviews) if a.pair_reviews else None,
        manifest_sha256=content_hash(a.review/'pairs.jsonl'), reviewed_images=len(table),
        confirmed_pairs=sum(p['review_status']=='confirmed' for p in final)))


if __name__ == '__main__':
    main()
