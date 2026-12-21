"""Print full-floor IoU on the common set without single-view fills."""
import argparse
import json
from pathlib import Path

from portallayout.evaluation.multiview_floors import evaluate


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True, help="Round-two predictions directory")
    print(json.dumps(evaluate(parser.parse_args().predictions), indent=2, allow_nan=False))
