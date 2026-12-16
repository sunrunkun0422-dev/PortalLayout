"""Prepare a new local PortalLayout floor dataset, or check an existing one."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from portallayout.datasets.layout_audit import verify
from portallayout.datasets.layout_floors import build
from portallayout.datasets.zind_floor_builder import write_json
from portallayout.datasets.zind_floor_dataset import read_json
from portallayout.visualization.layout_catalog import export_catalog


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("data/PortalLayout-ZInD-v1"))
    p.add_argument("--raw-root", type=Path, default=Path("../zind/data"))
    p.add_argument("--partition", type=Path, default=Path("../zind/zind_partition.json"))
    p.add_argument("--train-store", type=Path, default=Path("data/ZInD-FloorSet-v1/train_20261021"))
    p.add_argument("--eval-store", type=Path, default=Path("data/ZInD-FloorSet-v1/val_test_20261216"))
    p.add_argument("--verify-only", action="store_true")
    args = p.parse_args()
    if args.verify_only:
        result = verify(args.output)
        if result != read_json(args.output / "audit.json"):
            raise ValueError("The current dataset no longer matches the saved audit.")
        print(result)
        return
    target = args.output.resolve()
    if target.exists() or args.output.is_symlink() or args.raw_root.resolve() in target.parents:
        p.error("Choose a new output directory outside the raw dataset.")
    target.parent.mkdir(parents=True, exist_ok=True)
    # The staging directory must be at the same depth for relative RGB links.
    with TemporaryDirectory(dir=target.parent, prefix=".layout-") as stage:
        work = Path(stage)
        work.rmdir()
        summary = build(work, args.raw_root, args.partition, args.train_store, args.eval_store)
        export_catalog(work)
        write_json(work / "audit.json", verify(work))
        work.rename(target)
    for split, row in summary.items():
        print(split, row["all_rgb"], "two_per_room", row["strict_two"])
    print(target / "index.html")


if __name__ == "__main__":
    main()
