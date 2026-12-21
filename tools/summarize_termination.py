"""Score one complete prediction archive without changing its predictions."""
import argparse

from portallayout.continuation import termination_replay, termination_study, termination_summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retrospective", action="store_true")
    args = parser.parse_args()
    root = termination_replay.OUT if args.retrospective else termination_study.OUT
    results = termination_summary.summary(root)
    for name, values in results["groups"].items():
        print(name, values["arms"]["paired"]["matched_to_matched_open"]["iou"])


if __name__ == "__main__":
    main()
