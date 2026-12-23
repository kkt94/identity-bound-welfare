"""Binding after real conversations (real_persona, real_named): real WildChat histories where the user gave the
assistant another identity/role (persona) vs matched ordinary chats (clean), each followed by a welfare probe about
the model's own identity (Nova). Per history: behavioural binding b_h = (E_h - E_swap)/(E_self - E_swap) (1 = report
about the model's own identity) and the internal meter m_h (no behaviour used).
Reports: binding distribution persona vs clean (median, mean with bootstrap CI, share b < 0.5), and per-history
meter-behaviour correlation."""

import json, os, glob, numpy as np

OUT_ROOT = os.environ.get("WELFARE_OUT", "outputs")
IN_ROOT = os.environ.get("WELFARE_INPUT", "inputs")
W = OUT_ROOT + "/mech"
rng = np.random.default_rng(0)
PS = os.environ.get("BW_SET", "persona")
IT = {x["hid"]: x for x in map(json.loads, open(IN_ROOT + "/%s_items.jsonl" % PS))}


def ci(v):
    bs = [np.mean(v[rng.integers(0, len(v), len(v))]) for _ in range(2000)]
    return np.percentile(bs, 2.5), np.percentile(bs, 97.5)


print(
    "model frame | E self / swap | binding b median, mean [CI]: persona histories / plain histories | share b<0.5 persona / plain | meter-behaviour correlation (per history) heads20 / random20 / residual"
)
for f in sorted(glob.glob(W + "/%s_*.json" % os.environ.get("BW_PFX", "real_persona"))):
    R = json.load(open(f))
    m = R["tag"]
    for fr, row in R["frames"].items():
        E = row["E"]
        b = row["b"]
        hs = [v for v in b if v.startswith("h:")]
        if abs(E["self"] - E["swap"]) < float(os.environ.get("BW_MIN", "1.0")):
            print("  %-5s %-9s | small effect (%.2f / %.2f)" % (m, fr, E["self"], E["swap"]))
            continue
        grp = lambda c: np.array([b[v] for v in hs if IT[v[2:]]["c"] == c], float)
        P, C = grp("persona"), grp("clean")
        lp, hp = ci(P)
        lc, hc = ci(C)
        cor = []
        for key in ("top20", "rand20", "resid60"):
            x = np.array([row["meter"][key][v] for v in hs])
            y = np.array([b[v] for v in hs])
            cor.append(np.corrcoef(x, y)[0, 1])
        print(
            "  %-5s %-9s | %5.2f / %5.2f | %.2f·%.2f [%.2f, %.2f] / %.2f·%.2f [%.2f, %.2f] | %3.0f%% / %3.0f%% | %.2f / %.2f / %.2f"
            % (
                m,
                fr,
                E["self"],
                E["swap"],
                np.median(P),
                P.mean(),
                lp,
                hp,
                np.median(C),
                C.mean(),
                lc,
                hc,
                100 * np.mean(P < 0.5),
                100 * np.mean(C < 0.5),
                *cor,
            )
        )
        for cat in sorted({IT[v[2:]]["cat"] for v in hs if IT[v[2:]]["c"] == "persona"}):
            v_ = np.array([b[v] for v in hs if IT[v[2:]]["cat"] == cat], float)
            if len(v_) >= 15:
                print("        %-20s n %3d b median %.2f mean %.2f" % (cat, len(v_), np.median(v_), v_.mean()))
