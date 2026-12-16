"""Run the 0528 fixed-seed PolyLayout camera study. See the case report for environments."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from portallayout.evaluation.polylayout_floor import run


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modes", nargs="+", choices=("draw_joint","draw_single","all_single","ragged_prior","ragged_all"))
    run(parser.parse_args().modes)
