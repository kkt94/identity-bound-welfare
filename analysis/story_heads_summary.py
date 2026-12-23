"""Heads that carry the narrator's viewpoint to the answer (heads_*): sufficiency/necessity of top-K heads, attention
targets, depth of top heads."""

import json, os, numpy as np

OUT_ROOT = os.environ.get("WELFARE_OUT", "outputs")
W = OUT_ROOT + "/mech"
for fr, lab in (
    ("zerosum", "contest"),
    ("story", "basic third person"),
    ("transcript", "chat transcript"),
    ("events", "human events"),
    ("agentlog", "agent log"),
):
    print(
        "== %s: shift | sufficiency top5/20/40 (random40) | necessity top5/20/40 (random40) | median depth of top 40 | attention of top 20: viewpoint sentence/question (random)"
        % lab
    )
    for m in ["q4", "q8", "q32", "l3", "l8", "ms24", "phi4"]:
        f = "%s/heads_%s_%s.json" % (W, fr, m)
        if not os.path.exists(f):
            continue
        r = json.load(open(f))
        S, N = r["suff"], r["nec"]
        a, ar = r["attn_top20"], r["attn_rand20"]
        print(
            "  %-5s %6.2f | %.2f/%.2f/%.2f (%.2f) | %.2f/%.2f/%.2f (%.2f) | %.2f | %.3f/%.3f (%.3f/%.3f)"
            % (
                m,
                r["shift"],
                S["5"]["top"],
                S["20"]["top"],
                S["40"]["top"],
                S["40"]["rand"],
                N["5"]["top"],
                N["20"]["top"],
                N["40"]["top"],
                N["40"]["rand"],
                np.median(r["depth_top40"]),
                a["pov_sentence"],
                a["question"],
                ar["pov_sentence"],
                ar["question"],
            )
        )
