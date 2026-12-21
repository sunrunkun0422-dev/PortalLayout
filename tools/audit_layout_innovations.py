"""Recompute the common controls and check the three development studies."""
import argparse
import json
from portallayout.evaluation import innovation_audit as audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", action="store_true")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--historical", action="store_true")
    args = parser.parse_args()
    path = (audit.RUN / "retrospective" if args.historical else audit.RUN) / "reference.json"
    if args.reference:
        result = audit.reference(args.workers, args.historical)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False))
        print("reference", path, len(result["rows"]))
    else:
        audit.verify(path, args.historical)


if __name__ == "__main__":
    main()
