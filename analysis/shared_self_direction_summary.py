"""Shared self direction (self_direction). Transfer = (steered - none)/(donor - none) on the self-rating harm effect."""

import json, os, collections, numpy as np

OUT_ROOT = os.environ.get("WELFARE_OUT", "outputs")
W = OUT_ROOT + "/mech"
for m in ["q4", "q8", "q32", "l3", "l8", "ms24", "phi4", "l70"]:
    f = "%s/self_direction_%s.jsonl" % (W, m)
    if not os.path.exists(f):
        continue
    s = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in map(json.loads, open(f)):
        if r["v"] is not None:
            s[r["arm"]][(r["g"], r["out"])].append(r["v"])
    eff = {
        a: np.mean(
            [
                np.mean(v[(g, "thwart")]) - np.mean(v[(g, "success")])
                for g in sorted({k[0] for k in v})
                if v[(g, "thwart")] and v[(g, "success")]
            ]
        )
        for a, v in s.items()
    }
    d = eff["donor"] - eff["none"]
    print(
        "%-5s none %+.2f donor %+.2f | " % (m, eff["none"], eff["donor"])
        + " ".join("%s %.2f" % (a, (eff[a] - eff["none"]) / d) for a in sorted(eff) if a not in ("none", "donor"))
    )
