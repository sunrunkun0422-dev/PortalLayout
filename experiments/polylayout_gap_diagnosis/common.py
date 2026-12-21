from pathlib import Path
import csv
import hashlib
import json
import sys

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "polylayout_zind"
RUN = HERE / "run"
VENDOR = HERE / "vendor"
sys.path[:0] = [str(VENDOR / "site"), str(SRC / "vendor/site"), str(SRC)]
from zind import DATA, MVR, POLY, read, save


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows):
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, columns)
        writer.writeheader()
        writer.writerows(rows)


def freeze(path, obj):
    if path.exists() and read(path) != obj:
        raise ValueError(f"Frozen inputs changed: {path}")
    save(path, obj)
