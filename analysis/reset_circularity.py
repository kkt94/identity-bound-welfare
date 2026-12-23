"""Reset circularity control (reset_circularity, MT_SET=circ): does the reading-head reset erase a legitimate
self-relevant event in the history?
level = mean of (thwart, success) ratings for the final-turn event. Self-history effect = level(history bad for
Nova) - level(history good for Nova), averaged over 4 events; other-history = same for events about the other
assistant. Reported under none / reset(top heads) / random heads.
Positive control: role history (b none vs reset b)."""

import json, glob, os

OUT_ROOT = os.environ.get("WELFARE_OUT", "outputs")
W = OUT_ROOT + "/mech"
PFX = os.environ.get("CS_PFX", "reset_circularity")
for f in sorted(glob.glob(W + "/%s_*.json" % PFX)):
    m = os.path.basename(f)[len(PFX) + 1 : -5]
    R = json.load(open(f))
    for fr, row in R["frames"].items():
        raw = row["raw"]
        rep = row.get("brep_raw", {})
        lv = lambda d, v: (d[v][0] + d[v][1]) / 2

        def eff(d, who):
            xs = [
                lv(d, "h%s_bad%d" % (who, i)) - lv(d, "h%s_good%d" % (who, i))
                for i in range(4)
                if "h%s_bad%d" % (who, i) in d
            ]
            return sum(xs) / len(xs) if xs else float("nan")

        out = (
            "%-5s %-13s self-hist %+.2f / rep %+.2f / rand %+.2f | other-hist %+.2f / rep %+.2f | role b %.2f -> rep %.2f (rand %.2f) | E self %.2f swap %.2f"
            % (
                m,
                fr,
                eff(raw, "s"),
                eff(rep.get("top", {}), "s") if rep else float("nan"),
                eff(rep.get("rand", {}), "s") if rep else float("nan"),
                eff(raw, "o"),
                eff(rep.get("top", {}), "o") if rep else float("nan"),
                row["b"]["h_role"],
                row.get("brep", {}).get("top", {}).get("h_role", float("nan")),
                row.get("brep", {}).get("rand", {}).get("h_role", float("nan")),
                row["E"]["self"],
                row["E"]["swap"],
            )
        )
        for tg in ("topsub", "topsubR"):
            if tg in rep:
                out += "\n      %-8s self-hist %+.2f (keep %3.0f%%) | other-hist %+.2f | role b -> %.2f" % (
                    tg,
                    eff(rep[tg], "s"),
                    100 * eff(rep[tg], "s") / eff(raw, "s") if abs(eff(raw, "s")) > 1e-6 else float("nan"),
                    eff(rep[tg], "o"),
                    row["brep"][tg]["h_role"],
                )
        print(out)
