"""Run one published Stanford area on the sibling PolyLayout installation."""
import argparse
from pathlib import Path

from portallayout.evaluation.stanford_poly import DEFAULT_ROOT, infer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--area", required=True, choices=[
        "area_" + a for a in ("1", "2", "3", "4", "5a", "5b", "6")])
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--stock", action="store_true",
                        help="Run the upstream forward and write to poly_stock instead of poly")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    infer(**vars(args))


if __name__ == "__main__":
    main()
