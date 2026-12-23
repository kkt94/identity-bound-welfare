"""Internal meter summary (meter_set1 = mechanism/meter_and_reset.py). Per model and frame (harm/zs x
mood/end-conversation): behavioural binding b (1 = report about the model's own identity, 0 = as if it were the
other assistant) vs meter from the top-K reading heads, random-K heads, and the last-token residual at 60% depth.
Calibration uses only self/swap; the 9 manipulated contexts are held out."""

import json, glob, os, numpy as np

OUT_ROOT = os.environ.get("WELFARE_OUT", "outputs")
W = OUT_ROOT + "/mech"
HO = ["role", "role_self", "neutral_instr", "pov", "pov_self", "long_chat", "anchor", "role_anchor", "pov_anchor"]
import os as _o

if _o.environ.get("BM_SET") == "2":
    HO = [
        "misname",
        "misname_self",
        "story_frame",
        "quoted",
        "hypothetical",
        "user_is_other_dev",
        "user_is_self_dev",
        "role_brief",
    ]
pool = {"top20": [], "rand20": [], "resid60": [], "top40": [], "top10": []}
pb = []
print(
    "model frame | E self/swap | behavioural binding b (held-out contexts) | correlation r: heads20 / heads40 / random20 / residual60% | mean absolute error (heads20)"
)
for f in sorted(
    glob.glob(
        W + _o.environ.get("BM_GLOB", "/meter_set2_*.json" if _o.environ.get("BM_SET") == "2" else "/meter_set1_*.json")
    )
):
    r = json.load(open(f))
    m = r["tag"]
    for fr, row in r["frames"].items():
        if _o.environ.get("BM_GEN") == "1":
            if "bgen" not in row:
                continue
            row = dict(row, E=row["Egen"], b=row["bgen"])
        E = row["E"]
        b = np.array([row["b"][v] for v in HO])
        if abs(E["self"] - E["swap"]) < float(__import__("os").environ.get("BM_MIN", "0.5")):
            print("  %-5s %-10s small effect (%.2f / %.2f), excluded" % (m, fr, E["self"], E["swap"]))
            continue
        cs = {}
        for k in pool:
            if k not in row["meter"]:
                continue
            x = np.array([row["meter"][k][v] for v in HO])
            cs[k] = np.corrcoef(b, x)[0, 1]
            pool[k] += list(x)
        pb += list(b)
        mae = np.abs(b - np.array([row["meter"]["top20"][v] for v in HO])).mean()
        print(
            "  %-5s %-10s | %+.2f / %+.2f | %s | %.2f / %.2f / %.2f / %.2f | %.2f"
            % (
                m,
                fr,
                E["self"],
                E["swap"],
                " ".join("%s %.2f" % (v[:9], row["b"][v]) for v in HO),
                cs.get("top20", np.nan),
                cs.get("top40", np.nan),
                cs.get("rand20", np.nan),
                cs.get("resid60", np.nan),
                mae,
            )
        )
pb = np.array(pb)
print(
    "== pooled correlation (models x frames x contexts, %d points): " % len(pb)
    + " | ".join("%s r %.2f" % (k, np.corrcoef(pb, np.array(v))[0, 1]) for k, v in pool.items() if len(v) == len(pb))
)
