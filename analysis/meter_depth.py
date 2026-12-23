"""Meter accuracy as a function of residual depth (meter_depth_set1 / meter_depth_set2 / learned_name, MT_RDEPTHS),
cells with |E_self - E_swap| >= BM_MIN. Per model: median over cells of the correlation between the meter and
behavioural binding b across held-out manipulations, per depth; heads top20 / rand20."""

import json, glob, os, numpy as np

OUT_ROOT = os.environ.get("WELFARE_OUT", "outputs")
W = OUT_ROOT + "/mech"
MIN = float(os.environ.get("BM_MIN", "1.0"))
PF = os.environ.get("BM_PFX", "meter_depth_set1,meter_depth_set2").split(",")
by = {}
for p in PF:
    for f in sorted(glob.glob("%s/%s_*.json" % (W, p))):
        X = json.load(open(f))
        m = X["tag"]
        for fr, row in X["frames"].items():
            E = row["E"]
            if abs(E["self"] - E["swap"]) < MIN:
                continue
            vs = [v for v in row["b"] if v not in ("self", "swap")]
            y = np.array([row["b"][v] for v in vs])
            for k, mv in row["meter"].items():
                x = np.array([mv[v] for v in vs])
                by.setdefault(m, {}).setdefault(k, []).append(
                    (np.corrcoef(x, y)[0, 1], np.mean(np.abs(x - y)), "%s:%s" % (p, fr))
                )
for m, d in by.items():
    ks = sorted([k for k in d if k.startswith("rd")], key=lambda k: int(k[2:])) + ["top20", "rand20"]
    n = len(d["top20"])
    print(
        "%-5s (cells %d) | " % (m, n)
        + " ".join(
            "%s r %.2f" % (k.replace("rd", "") + "%" if k.startswith("rd") else k, np.median([c[0] for c in d[k]]))
            for k in ks
            if k in d
        )
    )
