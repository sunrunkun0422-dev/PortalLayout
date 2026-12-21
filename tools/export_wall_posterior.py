"""Extract full frozen Z3 and Z5 posteriors for source selection, checking saved depths."""
import argparse
from pathlib import Path

from portallayout.continuation.round2_inputs import save_selection
from portallayout.models.wall_posterior import load_models


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--device",default="cuda")
    args=parser.parse_args()
    models=load_models(args.source,("Z3","Z5"),args.device)
    save_selection(args.root,args.source,models,args.device)
