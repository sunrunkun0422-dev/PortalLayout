"""Score the saved PolyLayout case with Manifold3D, or draw it with Matplotlib."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("score","render"))
    if p.parse_args().stage=="score":
        from portallayout.evaluation.polylayout_score import score
        score()
    else:
        from portallayout.evaluation.polylayout_figures import render, interactive
        render()
        interactive()
