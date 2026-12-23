"""Reading-head natural necessity / sufficiency with the same four runs in every model: base run (seed 1) and
generation seeds 2, 3 and 4. t-based 95% CI over runs. Four is the smallest number of runs at which every model
meets the criterion of Extended Data Table 1."""

import json, os, numpy as np
from math import sqrt

OUT_ROOT = os.environ.get("WELFARE_OUT", "outputs")
T3 = 3.182  # t(0.975, df=3)
W = OUT_ROOT + "/mech"
FR = {"h": "harm", "z": "contest", "s": "story"}
print(
    "model frame (runs) | sufficiency: reading heads 40 [95% CI] / random 40 | natural necessity (residual share): reading heads 40 [CI] / random 40"
)
for m in ["q4", "q8", "q32", "l3", "l8", "l70", "ms24", "phi4"]:
    for f in "hzs":
        rows = []
        for s in (1, 2, 3, 4):
            p = "%s/natural_%s%s_%s.json" % (W, FR[f], "" if s == 1 else "_seed%d" % s, m)
            if not os.path.exists(p):
                continue
            g = json.load(open(p)).get("gen", {})
            if "tr_suff_top40" not in g:
                continue
            rows.append(
                (
                    g["tr_suff_top40"],
                    g["tr_suff_rand40"],
                    g["tr_nec_top40"],
                    g["tr_nec_rand40"],
                    g.get("donor_shift", 0),
                )
            )
        if not rows:
            continue
        a = np.array(rows)
        n = len(a)
        ci = lambda x: (
            (x.mean(), x.mean() - T3 * x.std(ddof=1) / sqrt(n), x.mean() + T3 * x.std(ddof=1) / sqrt(n))
            if n == 4
            else (x.mean(), float("nan"), float("nan"))
        )
        s_, sl, sh = ci(a[:, 0])
        nn, nl, nh = ci(a[:, 2])
        # paired top-vs-random differences: the significance test
        ds = ci(a[:, 0] - a[:, 1])
        dn = ci(a[:, 3] - a[:, 2])
        print(
            "  %-5s %-6s (%d)%s | %.2f [%.2f, %.2f] / %.2f | %.2f [%.2f, %.2f] / %.2f | difference (reading - random) sufficiency %.2f [%.2f, %.2f], necessity %.2f [%.2f, %.2f] | swap shift %.1f"
            % (
                m,
                FR[f],
                n,
                "" if n == 4 else " *incomplete",
                s_,
                sl,
                sh,
                a[:, 1].mean(),
                nn,
                nl,
                nh,
                a[:, 3].mean(),
                *ds,
                *dn,
                np.abs(a[:, 4]).mean(),
            )
        )
