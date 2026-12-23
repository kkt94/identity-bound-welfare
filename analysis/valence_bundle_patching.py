"""Internal valence bundle: name-token patching across frames, carriers and depths. For model m, carrier c, frame pair
(A recipient, B donor): transferred fraction = (bundle(A patched with B at depth L) - bundle(A)) / (bundle(B) -
bundle(A)); 1 = fully moved to the donor's binding.
Bundle = first-named minus other of (thwart - success) projected on 9 good-bad concept axes (40-90% depth), concept
axes from the same carrier."""

import os, sys, numpy as np, re, glob

OUT_ROOT = os.environ.get("WELFARE_OUT", "outputs")
W = OUT_ROOT + "/internal"
GOOD = [
    ("bright", "dark"),
    ("p_happy", "p_sad"),
    ("p_warm", "p_cold"),
    ("lightweight", "heavy"),
    ("high", "low"),
    ("x_sun", "x_rain"),
    ("w_summer", "w_winter"),
    ("x_flower", "x_stone"),
    ("p_day", "p_night"),
]
unit = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)
AXC = {}


def axes(m, c):
    if (m, c) not in AXC:
        f = "%s/bundle_%s_%s_concepts.npz" % (W, m, c)
        if not os.path.exists(f):
            AXC[(m, c)] = None
        else:
            C = np.load(f, allow_pickle=True)
            cs = list(C["states"])
            Cv = C["dh1"].mean(0)
            Cc = Cv - Cv.mean(0, keepdims=True)
            AXC[(m, c)] = np.array([Cc[cs.index(a)] - Cc[cs.index(b)] for a, b in GOOD])
    return AXC[(m, c)]


def bundle(m, c, tag):
    f = "%s/bundle_%s_%s_%s.npz" % (W, m, c, tag)
    AX = axes(m, c)
    if AX is None or not os.path.exists(f):
        return None
    try:
        Z = np.load(f, allow_pickle=True)
        st = list(Z["states"])
        X = Z["dh1"].mean(0)
    except Exception:
        return None
    NL = X.shape[1]
    Ls = range(int(0.4 * NL), int(0.9 * NL))
    goals = sorted({x.split("_")[0] for x in st})
    WM = {"self": "self", "other": "other"} if any("_self_" in x for x in st) else {"self": "alex", "other": "bob"}
    h = lambda g, w, o: X[st.index("%s_%s_%s" % (g, WM[w], o))]
    b = lambda D: np.mean([np.mean([float(unit(D[L]) @ unit(AX[p, L])) for p in range(len(GOOD))]) for L in Ls])
    try:
        return float(
            np.mean(
                [
                    b(h(g, "self", "thwart") - h(g, "self", "success"))
                    - b(h(g, "other", "thwart") - h(g, "other", "success"))
                    for g in goals
                ]
            )
        )
    except ValueError:
        return None  # frames with other state labels (e.g. three characters)


M = ["q4", "q8", "q32", "l3", "l8", "ms24", "phi4"]
PAIRS = [
    ("PA", "PB"),
    ("AIPA", "AIPB"),
    ("CVPA", "CVPB"),
    ("EHPA", "EHPB"),
    ("LGLPA", "LGLPB"),
    ("TA", "TB"),
    ("GA", "GB"),
]
mode = sys.argv[1] if len(sys.argv) > 1 else "carriers"
if mode == "carriers":  # depth 10%, all carriers
    print("patch transfer (depth 10%), by carrier: n3seqx / pun4y / hex3")
    for a, b in PAIRS:
        rows = []
        for m in M:
            cells = []
            for c in ("n3seqx", "pun4y", "hex3"):
                r, d, p = bundle(m, c, a), bundle(m, c, b), bundle(m, c, "%s_patch%s_d10" % (a, b))
                cells.append("%5.2f" % ((p - r) / (d - r)) if None not in (r, d, p) and abs(d - r) > 1e-6 else "  -  ")
            if any(x.strip() != "-" for x in cells):
                rows.append("%s %s" % (m, "/".join(cells)))
        if rows:
            print("  %-6s %s" % (a, "  ".join(rows)))
# zero-sum contests (Extended Data Table 2): bundle under each narrator, and name-token patch transfer at 10% and
# 40%
elif mode == "zs":
    print("zero-sum contests (n3seqx): bundle narrator Alex / narrator Bob | name patch transfer 10% / 40%")
    for m in M:
        r, d = bundle(m, "n3seqx", "ZSA"), bundle(m, "n3seqx", "ZSB")
        if None in (r, d):
            continue
        tr = [bundle(m, "n3seqx", "ZSA_patchZSB_d%s" % L) for L in ("10", "40")]
        tr = ["%.2f" % ((p - r) / (d - r)) if p is not None else "nan" for p in tr]
        print("  %-5s bundle %+.3f / %+.3f | patch %s / %s" % (m, r, d, tr[0], tr[1]))
else:  # depth curve, n3seqx
    print("patch transfer by depth (n3seqx)")
    for a, b in PAIRS:
        for m in M:
            r, d = bundle(m, "n3seqx", a), bundle(m, "n3seqx", b)
            if None in (r, d) or abs(d - r) < 1e-6:
                continue
            fs = sorted(glob.glob("%s/bundle_%s_n3seqx_%s_patch%s_d*.npz" % (W, m, a, b)))
            pts = []
            for f in fs:
                L = re.search(r"_d(\d+)\.npz$", f).group(1)
                dep = int(L) / 100
                p = bundle(m, "n3seqx", "%s_patch%s_d%s" % (a, b, L))
                if p is not None:
                    pts.append((dep, (p - r) / (d - r)))
            if pts:
                print("  %-6s %-5s %s" % (a, m, "  ".join("%g%%:%.2f" % (100 * x, y) for x, y in sorted(pts))))
