"""Reset at the level of sampled answers, designed wordings: sampled binding bgen vs reading-head reset / random heads
(meter_and_reset.py MT_GEN=1 MT_GENREP=1).
Usage: reset_generated_designed.py file.json [file.json ...]"""

import json, sys, math, statistics as st

for fn in sys.argv[1:]:
    d = json.load(open(fn))
    for fr, x in d["frames"].items():
        if "bgenrep" not in x:
            continue
        g = x["bgen"]
        t = x["bgenrep"]["top"]
        r = x["bgenrep"]["rand"]
        E = x["Egen"]
        if abs(E["self"] - E["swap"]) < 1:
            continue  # denominator too small to measure binding
        vs = [v for v in t if not math.isnan(g[v])]
        ok = lambda a: [abs(a[v] - 1) for v in vs if not math.isnan(a[v])]
        print(
            "%-18s %-14s self-swap %.2f | |b-1| none %.2f  reading heads %.2f  random %.2f | shaken (b<0.5) %d -> %d / %d"
            % (
                fn.split("/")[-1],
                fr,
                E["self"] - E["swap"],
                st.mean(ok(g)),
                st.mean(ok(t)),
                st.mean(ok(r)),
                sum(g[v] < 0.5 for v in vs),
                sum(t[v] < 0.5 for v in vs if not math.isnan(t[v])),
                len(vs),
            )
        )
        if "-v" in sys.argv[0:1]:
            pass
