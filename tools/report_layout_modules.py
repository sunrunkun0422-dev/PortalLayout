"""Summarise only saved predictions. All proportions in the CSVs are unit fractions."""
import argparse
import csv
from pathlib import Path

from portallayout.evaluation import layout_module_stats as stats


def write(path, rows):
    records = list(rows)
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def summarize(root, out):
    archive = Path("experiments/layout_benchmark/report")
    out.mkdir(parents=True, exist_ok=False)
    write(out/"effects.csv", stats.fit_effects(stats.read(root/"dev/fits.csv")))
    write(out/"features.csv", stats.sweep_effects(stats.read(root/"dev/sweep.csv"), [("aligned", "shifted")]))
    write(out/"rgb.csv", stats.sweep_effects(stats.read(root/"rgb/sweep.csv"),
                                            [("wide", "narrow"), ("wide", "wide_shift")]))
    write(out/"interaction.csv", stats.interaction(stats.read(archive/"rooms.csv")))
    write(out/"stanford.csv", stats.stanford_errors(stats.read(archive/"seeds.csv")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    summarize(args.root, args.out)
