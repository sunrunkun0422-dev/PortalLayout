"""Choose replaceable whole-room fits on training predictions, never on test IoU."""
from collections import defaultdict
from itertools import combinations
from statistics import mean

from portallayout.continuation import verify
from portallayout.continuation.inputs import public
from portallayout.partition import reconstruction as backend

BASE = ("base", "discount", "fixed", "rebuilt", "sample_2_0", "sample_2_1",
        "sample_4_0", "sample_4_2")
EXTRA = ("extra0", "extra1")
PHASES = dict(zip(BASE[4:] + EXTRA, [(2, 0), (2, 1), (4, 0), (4, 2), (4, 1), (4, 3)]))


def training_costs(obs):
    sample, depth = public(obs), obs["depth"]
    corrected, mask, _ = verify.verify(sample, depth, minimum=backend.MINIMUM)
    if not mask.any():
        return None
    _, _, audit, _ = backend._geometry_call(verify.variants, sample, depth,
                                             minimum=backend.MINIMUM, include_review=False)
    if tuple(audit["costs"]) != BASE:
        raise ValueError("Incomplete training pool")
    return audit["costs"]


def schedule(rows):
    """A fixed one- or two-slot replacement schedule, including all triggered seeds."""
    by_home = defaultdict(list)
    for row in rows:
        if row["costs"] is not None:
            by_home[row["uid"].split("/")[0]].append(row["costs"])
    if not by_home:
        raise ValueError("No triggered training rooms")

    def penalty(costs, omit):
        valid = {k: v for k, v in costs.items() if v is not None}
        return min(v for k, v in valid.items() if k not in omit) - min(valid.values())

    tables, drop = {}, {"0": []}
    for n in (1, 2):
        options = []
        for omit in combinations(BASE[1:], n):
            increase = mean(mean(penalty(c, omit) for c in costs)
                            for costs in by_home.values())
            options.append(dict(omit=list(omit), increase=increase))
        tables[str(n)] = options
        drop[str(n)] = min(options, key=lambda x: x["increase"])["omit"]
    return dict(drop=drop, tables=tables, homes=len(by_home),
                triggered=sum(map(len, by_home.values())), total=len(rows))
