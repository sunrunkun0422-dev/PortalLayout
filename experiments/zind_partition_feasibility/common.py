import gzip
import hashlib
import json
import os
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
CFG = yaml.safe_load((HERE / 'config.yaml').read_text())
ROOT = PROJECT / CFG['root']
OUT = HERE / 'outputs'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8') as stream:
        return json.load(stream)


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.%s.tmp' % os.getpid())
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(tmp, 'wt', encoding='utf-8') as stream:
        json.dump(obj, stream, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    tmp.replace(path)


def fingerprint(files):
    return digest(b''.join((HERE / f).read_bytes() for f in files))


def write_rows(path, rows):
    import csv
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(rows)


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, allow_nan=False, separators=(',', ':')) + '\n')

