"""Lock geometric parameters using the 103 source rooms."""
import argparse
from pathlib import Path
from portallayout.evaluation.round2_selection import run


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--selection",type=Path)
    p.add_argument("--workers",type=int,default=6)
    p.add_argument("--limit",type=int)
    run(**vars(p.parse_args()))
