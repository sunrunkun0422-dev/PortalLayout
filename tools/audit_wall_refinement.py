"""Record source and weight hashes, and verify archived Poly and T2 controls."""
import argparse
from pathlib import Path

from portallayout.evaluation.round2_audit import run

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("root","source","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    args=parser.parse_args()
    for row in run(**vars(args)):
        print(row["contrast"],row["valid"],row["left"],row["right"],row["delta"])
