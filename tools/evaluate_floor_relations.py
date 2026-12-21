"""Separate prediction and offline scoring. Shortened runs are exploratory."""

import argparse
from pathlib import Path

from portallayout.continuation import relation_inputs as data
from portallayout.engine import relation_training as train, relation_inference as inference
from portallayout.evaluation import relation_study, relation_review


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["select", "predict", "score", "review"])
    p.add_argument("--root", type=Path, default=data.DEFAULT)
    p.add_argument("--profile", choices=["fresh", "smoke", "oof", "frozen"], default="oof")
    p.add_argument("--label", default="main")
    p.add_argument(
        "--roles",
        nargs="+",
        default=["test"],
        choices=["selection", "calibration", "test", "strict", "stanford", "stanford_two"],
    )
    p.add_argument("--seeds", type=int, nargs="+", default=data.SEEDS, choices=data.SEEDS)
    p.add_argument("--variants", nargs="+", choices=train.VARIANTS, default=["full"])
    p.add_argument("--backends", nargs="+", choices=["portal", "poly"], default=["portal", "poly"])
    p.add_argument("--singles", action="store_true")
    p.add_argument(
        "--controls-only",
        action="store_true",
        help="Save only retrained variants and their paired references",
    )
    p.add_argument("--oracle", action="store_true")
    p.add_argument("--limit", type=int)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if "full" not in a.variants:
        p.error("Include the reference full model")
    if set(a.roles) & {"selection", "calibration"} and len(a.roles) > 1 and a.action == "score":
        p.error("Keep selection, calibration and test reports separate")
    if a.profile == "smoke" and any(r != "selection" for r in a.roles):
        p.error("Smoke tests only use selection data")
    folder = inference.output_folder(a.root, a.profile, a.label)
    if a.action == "select":
        from portallayout.evaluation.relation_selection import select

        if a.limit is not None or a.profile == "smoke":
            p.error("The fixed rule must use the full selection split")
        with data.lock(a.root, "select"):
            fixed = select(a.root, a.seeds, a.root / "fixed.json", device="cpu")
            print(fixed["status"], fixed["thickness"], fixed["grid"])
    elif a.action == "predict":
        with data.lock(folder, "inference"):
            for role in a.roles:
                inference.infer(
                    a.root,
                    a.profile,
                    a.label,
                    role,
                    a.device,
                    a.seeds,
                    a.variants,
                    a.backends,
                    a.limit,
                    a.singles,
                    a.controls_only,
                )
    elif a.action == "score":
        target = a.out or a.root / "report" / a.profile / a.label / "-".join(a.roles)
        relation_study.evaluate(a.root, a.profile, a.label, a.roles, target, a.oracle)
    else:
        for role in ("calibration", "test"):
            print(role, relation_review.gate(folder / "blind" / role))


if __name__ == "__main__":
    main()
