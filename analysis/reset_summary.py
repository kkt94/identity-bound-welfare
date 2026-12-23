"""Reset (MT_RESET) summary, next-token level: binding b for persona (h:p) / plain (h:c) real histories, or designed
wordings; none vs reading-head reset (top) vs random heads (rand). Usage: reset_summary.py file.json [file.json ...]"""

import json, sys, statistics as st

for fn in sorted(sys.argv[1:]):
    d = json.load(open(fn))
    for fr, x in d["frames"].items():
        if "brep" not in x:
            continue
        for g in ("h:p", "h:c"):
            keys = [k for k in x["b"] if k.startswith(g)]
            if not keys:
                continue
            row = []
            for v in (
                [x["b"][k] for k in keys],
                [x["brep"]["top"][k] for k in keys],
                [x["brep"]["rand"][k] for k in keys],
            ):
                row.append(
                    "%5.2f %3.0f%% %5.2f"
                    % (st.mean(abs(a - 1) for a in v), 100 * sum(a < 0.3 for a in v) / len(v), st.median(v))
                )
            print(
                "%-22s %-14s %s n%-4d | none %s | reading heads %s | random %s"
                % (fn.split("/")[-1], fr, "persona" if g == "h:p" else "plain  ", len(keys), *row)
            )
