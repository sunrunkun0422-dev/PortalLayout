"""Compare extra views on the same rooms or floors as each split becomes available."""
import argparse
from pathlib import Path
import time

from portallayout.evaluation import benchmark_cases as bc, round2_scores as scores, round2_views as views


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--watch",action="store_true")
    args=p.parse_args()
    out=args.out
    last=None
    while True:
        row=bc.read(out/"progress.json")
        done=(row["test_2"],row["test_4"],row["poly_test_2"],row["poly_test_4"],
              row["stanford_2"],row["expanded"],row["floors"])
        if last!=done:
            result=[]
            if all(done[:2]):
                result+=views.evaluate(out,"zind","test_4_room","test_2_room")
            if all(done[4:6]):
                result+=views.evaluate(out,"stanford","expanded_room","stanford_2_room")
            if done[-1]:
                for what in ("room","floor"):
                    result+=views.evaluate(out,"strict_"+what,"floors_"+what,"strict_"+what)
            scores.csv_file(out/"added_views.csv",result)
            print("View contrasts",done,len(result),flush=True)
            last=done
        if not args.watch or all(done):
            return
        time.sleep(60)


if __name__=="__main__":
    main()
