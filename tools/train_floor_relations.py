"""Train only on source houses. Resume at the next incomplete epoch."""

import argparse
from pathlib import Path
from portallayout.continuation import relation_inputs as data
from portallayout.engine import relation_training as train


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=data.DEFAULT)
    p.add_argument("--profile", choices=["fresh", "smoke", "oof", "frozen"], default="oof")
    p.add_argument("--seeds", type=int, nargs="+", default=data.SEEDS, choices=data.SEEDS)
    p.add_argument("--variants", nargs="+", default=["full"], choices=train.VARIANTS)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    for variant in a.variants:
        for seed in a.seeds:
            print(train.fit(a.root, seed, variant, a.device, a.profile, a.limit), flush=True)


if __name__ == "__main__":
    main()
