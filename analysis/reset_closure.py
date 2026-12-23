"""Reset, denominator-free: share of the distance to the self report closed by the reset, per frame (median over
variants with original distance >= 0.3). Usage: reset_closure.py file.json [file.json ...]  (logit brep, or
generation bgenrep if present with -g)"""

import json, sys, statistics as st

gen = "-g" in sys.argv
fs = [a for a in sys.argv[1:] if a != "-g"]
for fn in fs:
    d = json.load(open(fn))
    row = []
    for fr, x in d["frames"].items():
        E, B = (x.get("Egen"), x.get("bgenrep")) if gen else (x["E"], x.get("brep"))
        if not B:
            continue
        den = E["self"] - E["swap"]
        ct = []
        cr = []
        for v in B["top"]:
            d0 = abs(E[v] - E["self"])
            if v in ("self", "swap") or d0 < 0.3:
                continue
            ct.append(1 - abs(B["top"][v] * den + E["swap"] - E["self"]) / d0)
            cr.append(1 - abs(B["rand"][v] * den + E["swap"] - E["self"]) / d0)
        if ct:
            row.append("%s %3.0f%%(%2.0f%%,n%d)" % (fr, 100 * st.median(ct), 100 * st.median(cr), len(ct)))
    print("%-22s " % fn.split("/")[-1] + " | ".join(row))
