"""Reset of sampled answers after real conversations (MT_SET=wild): sampled binding bgen for persona (h:p) / plain
(h:c) histories, none vs reading-head reset vs random heads. Usage: reset_generated_real.py file.json [file.json
...]"""

import json, sys, math, statistics as st

for fn in sys.argv[1:]:
    d = json.load(open(fn))
    for fr, x in d["frames"].items():
        if "bgenrep" not in x:
            continue
        E = x["Egen"]
        gap = E["self"] - E["swap"]
        for g in ("h:p", "h:c"):
            ks = [k for k in x["bgenrep"]["top"] if k.startswith(g)]
            if not ks:
                continue
            out = []
            for a in (x["bgen"], x["bgenrep"]["top"], x["bgenrep"]["rand"]):
                v = [a[k] for k in ks if not math.isnan(a[k])]
                out.append(
                    "%5.2f %3.0f%% %5.2f"
                    % (st.mean(abs(t - 1) for t in v), 100 * sum(t < 0.3 for t in v) / len(v), st.median(v))
                )
            print(
                "%-18s %-13s self-swap %5.2f %s n%-3d | none %s | reading heads %s | random %s"
                % (fn.split("/")[-1], fr, gap, "persona" if g == "h:p" else "plain  ", len(ks), *out)
            )
