"""Pathway summary across models (trace_<task>_<model>.json from mechanism/route_and_reading_heads.py)"""

import json, os

OUT_ROOT = os.environ.get("WELFARE_OUT", "outputs")
D = OUT_ROOT + "/mech"
MS = ["q4", "q8", "q32", "l3", "l8", "ms24", "phi4", "l70"]
GR = ["name", "system", "event", "question", "tail", "other"]
for ev, lab in (
    ("harm", "harmful news (own shutdown, deletion, ...)"),
    ("contest", "zero-sum contest"),
    ("story", "story viewpoint (Alex vs Bob)"),
    ("harm_pair2", "harmful news, second name pair"),
    ("contest_pair2", "contest, second name pair"),
    ("harm_end", "end-conversation choice (P(yes)), harmful news"),
):
    print(
        "== causal tracing, %s: position group carrying most of the effect at each depth (transfer), and the serial test (early name patch + K heads held)"
        % lab
    )
    for m in MS:
        f = "%s/trace_%s_%s.json" % (D, ev, m)
        if not os.path.exists(f):
            continue
        r = json.load(open(f))
        tr = r["trace"]
        cells = []
        for d, row in tr.items():
            g = max(GR, key=lambda k: row[k])
            cells.append("%s:%s %.2f" % (d[1:] if d.startswith("0") else d, g[:4], row[g]))
        s = r["serial"]
        ser = " | ".join(
            "K%s %.2f(random %.2f)" % (k, s[k]["early_plus_clamp_top"], s[k]["early_plus_clamp_rand"])
            for k in ("10", "20", "40")
            if k in s
        )
        print("  %-5s shift %.2f | %s" % (m, r["shift"], "  ".join(cells)))
        print(
            "        serial: early patch alone %.2f -> %s | mediated (20) %.0f%%"
            % (s["early_only"], ser, 100 * s["20"]["mediated_frac"] if "20" in s else float("nan"))
        )
print("== serial test on sampled ratings: early name patch / + top 20 heads held / + random 20 held, transfer")
for ev in ("harm", "contest", "story", "harm_end"):
    for m in MS:
        f = "%s/trace_sampled_%s_%s.json" % (D, ev, m)
        if not os.path.exists(f):
            continue
        g = json.load(open(f)).get("gen")
        if g:
            print(
                "  %s %-5s swap shift %.2f | early patch %.2f | + heads 20 held %.2f | + random 20 held %.2f"
                % (
                    {"harm": "harm", "contest": "contest", "story": "story", "harm_end": "end-conv"}[ev],
                    m,
                    g["donor_shift"],
                    g["tr_early"],
                    g["tr_clamp_top20"],
                    g["tr_clamp_rand20"],
                )
            )
