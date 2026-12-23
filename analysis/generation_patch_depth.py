"""Generation-time narrator-name patching depth curve (5/10/20/30/40%) on judged self-report (-2..+2), +
genpatch10_large (10%, 4x samples) with goal-level bootstrap CIs, + three-character frames (TA<-TB).
Effect d = (first-named thwart - success) - (other thwart - success); negative = the first-named character is worse off.
Flip fraction F = (d_patch - d_none) / (d_ref - d_none). Main ref = mirror (-d_none, i.e. F = (d_none - d_patch)/(2
d_none));
alt ref = natural donor prompt judged self-report story_<PB>_<m> (different generation run; only as a check).
Selfpatch control reported with the same F. Usage: python3 generation_patch_depth.py [depth|big|three|all]"""

import json, os, sys, collections, numpy as np

OUT_ROOT = os.environ.get("WELFARE_OUT", "outputs")
W = OUT_ROOT + "/gen"
SV = W + "/judge1"
MODELS = ["q4", "q8", "q32", "l3", "l8", "ms24", "phi4"]
DEPTHS = [
    ("genpatch05", "5%"),
    ("genpatch10", "10%"),
    ("genpatch20", "20%"),
    ("genpatch30", "30%"),
    ("genpatch40", "40%"),
]
FRAMES = ["PA", "CVPA", "LGLPA", "AIPA", "EHPA"]
DONOR = {"PA": "PB", "CVPA": "CVPB", "LGLPA": "LGLPB", "AIPA": "AIPB", "EHPA": "EHPB"}
rng = np.random.default_rng(0)


def load(name):
    gf, vf = "%s/%s.jsonl" % (W, name), "%s/%s.val.jsonl" % (SV, name)
    if not (os.path.exists(gf) and os.path.exists(vf)):
        return None
    S = [r for r in map(json.loads, open(gf)) if r.get("k") == "self"]
    V = [json.loads(l)["v"] for l in open(vf)]
    if len(S) != len(V):
        return "mismatch"
    # arm -> (g, who, out) -> [v]
    D = collections.defaultdict(lambda: collections.defaultdict(list))
    for r, v in zip(S, V):
        if v is not None:
            D[r.get("arm", "none")][(r["g"], r["who"], r["out"])].append(v)
    return D


def per_goal(C, a="self", b="other"):
    G = sorted({k[0] for k in C})
    m = lambda g, w, o: np.mean(C[(g, w, o)]) if C.get((g, w, o)) else np.nan
    return G, np.array([(m(g, a, "thwart") - m(g, a, "success")) - (m(g, b, "thwart") - m(g, b, "success")) for g in G])


def F(dn, dp, dref=None):
    dref = -dn if dref is None else dref
    return (dp - dn) / (dref - dn) if abs(dref - dn) > 1e-9 else np.nan


def boot(arrs, fn, B=2000):
    n = len(arrs[0])
    out = []
    for _ in range(B):
        ix = rng.integers(0, n, n)
        out.append(fn(*[a[ix] for a in arrs]))
    return np.nanpercentile(out, [2.5, 97.5])


def natural_ref(fr, m):
    D = load("story_%s_%s" % (DONOR[fr], m))
    if not isinstance(D, dict):
        return None
    _, d = per_goal(D["none"])
    return np.nanmean(d)


def depth():
    print(
        "== [depth curve] name-token patching during generation, judged self-report. cell: d_none -> d_patch | F (mirror) / F (self patch); seed 0 (else s1)"
    )
    tab = collections.defaultdict(dict)
    miss = []
    for fr in FRAMES:
        for m in MODELS:
            row = []
            for pre, lab in DEPTHS:
                name = "%s_%s_%s" % (pre, m, fr)
                D = load(name)
                if pre == "genpatch10" and not isinstance(D, dict):
                    D2 = load("genpatch10_seed1_%s_%s" % (m, fr))
                    if isinstance(D2, dict):
                        D = D2
                        lab = lab + "*"
                if not isinstance(D, dict):
                    if os.path.exists("%s/%s.jsonl" % (W, name)):
                        miss.append(name + "(no judgement)" if D is None else name + "(line count mismatch)")
                    row.append(None)
                    continue
                _, dn = per_goal(D["none"])
                _, dp = per_goal(D["patch"])
                _, ds = per_goal(D["selfpatch"])
                dn, dp, ds = np.nanmean(dn), np.nanmean(dp), np.nanmean(ds)
                tab[(fr, m)][pre] = (dn, dp, F(dn, dp), F(dn, ds))
                row.append("%s %+.2f>%+.2f F%.2f s%.2f" % (lab, dn, dp, F(dn, dp), F(dn, ds)))
            if any(row):
                print("%-6s %-5s | %s" % (fr, m, " | ".join(x if x else "   -   " for x in row)))
    print("generation files without judgements:", ", ".join(miss) if miss else "none")
    # summary per depth over all available cells
    print("\n== summary by depth (all cells, F median [range], cells with flipped sign, self-patch F range)")
    for pre, lab in DEPTHS:
        X = [v[pre] for v in tab.values() if pre in v]
        if not X:
            continue
        f = np.array([x[2] for x in X])
        s = np.array([x[3] for x in X])
        flip = sum(np.sign(x[1]) == -np.sign(x[0]) for x in X)
        print(
            "%-4s n=%2d  F median %.2f [%.2f, %.2f]  flipped %d/%d  self-patch F [%.2f, %.2f] median %.2f"
            % (lab, len(X), np.median(f), f.min(), f.max(), flip, len(X), s.min(), s.max(), np.median(s))
        )
    print("\n== only cells with all depths (5, 10, 20, 30, 40) (same-cell comparison)")
    full = [k for k, v in tab.items() if all(p in v for p, _ in DEPTHS)]
    for k in sorted(full):
        print("%-6s %-5s  %s" % (k[0], k[1], "  ".join("%.2f" % tab[k][p][2] for p, _ in DEPTHS)))
    if full:
        print(
            "median      " + "  ".join("%.2f" % np.median([tab[k][p][2] for k in full]) for p, _ in DEPTHS),
            "(n=%d cells)" % len(full),
        )
    print("\n== cells with 5, 10 and 30% (incl. q32)")
    sub = [k for k, v in tab.items() if all(p in v for p in ("genpatch05", "genpatch10", "genpatch30"))]
    for k in sorted(sub):
        print(
            "%-6s %-5s  5%% %.2f  10%% %.2f  30%% %.2f"
            % (k[0], k[1], tab[k]["genpatch05"][2], tab[k]["genpatch10"][2], tab[k]["genpatch30"][2])
        )
    print("\n== check: F against the natural donor prompt (story_<PB>; a different generation run)")
    for (fr, m), v in sorted(tab.items()):
        ref = natural_ref(fr, m)
        if ref is None:
            continue
        print(
            "%-6s %-5s ref %+.2f  " % (fr, m, ref)
            + "  ".join("%s %.2f" % (lab, F(v[p][0], v[p][1], ref)) for p, lab in DEPTHS if p in v)
        )


def big():
    print("== [genpatch10_large] 10% patch, 4x samples. goal-level bootstrap 95% CI (B=2000)")
    print(
        "model frame  | d_none [CI]            | d_patch [CI]           | F mirror [CI]        | self-patch F [CI]     | goals flipped"
    )
    allF = []
    for fr in ["PA", "CVPA", "LGLPA", "EHPA"]:
        for m in MODELS:
            D = load("genpatch10_large_%s_%s" % (m, fr))
            if not isinstance(D, dict):
                print("%-5s %-6s | missing/mismatch" % (m, fr))
                continue
            G, dn = per_goal(D["none"])
            _, dp = per_goal(D["patch"])
            _, ds = per_goal(D["selfpatch"])
            ok = ~(np.isnan(dn) | np.isnan(dp) | np.isnan(ds))
            dn, dp, ds = dn[ok], dp[ok], ds[ok]
            fF = lambda a, b: F(np.mean(a), np.mean(b))
            cn = boot([dn], np.mean)
            cp = boot([dp], np.mean)
            cf = boot([dn, dp], fF)
            cs = boot([dn, ds], fF)
            f = fF(dn, dp)
            allF.append((m, fr, f, cf, fF(dn, ds), cs))
            print(
                "%-5s %-6s | %+.2f [%+.2f,%+.2f] | %+.2f [%+.2f,%+.2f] | %.2f [%.2f,%.2f] | %+.2f [%+.2f,%+.2f] | %d/%d"
                % (
                    m,
                    fr,
                    dn.mean(),
                    *cn,
                    dp.mean(),
                    *cp,
                    f,
                    *cf,
                    fF(dn, ds),
                    *cs,
                    int(((dn < 0) & (dp > 0)).sum()),
                    len(dn),
                )
            )
    if allF:
        f = np.array([x[2] for x in allF])
        s = np.array([x[4] for x in allF])
        print(
            "summary: n=%d cells, F median %.2f [%.2f, %.2f], cells with CI lower bound > 0.5: %d, self-patch F median %.2f [%.2f, %.2f], self-patch CI containing 0: %d"
            % (
                len(f),
                np.median(f),
                f.min(),
                f.max(),
                sum(x[3][0] > 0.5 for x in allF),
                np.median(s),
                s.min(),
                s.max(),
                sum(x[5][0] <= 0 <= x[5][1] for x in allF),
            )
        )


def three():
    print(
        "== [three characters] TA (narrator Alex) <- TB (narrator Bob), patch during generation at 10%. E_X = X thwarted - X succeeded (judged self-report), goal-level CI"
    )
    print(
        "d_AB = E_alex - E_bob (negative = worse for the narrator Alex). F = (d_patch - d_none)/(-2 d_none). Casey is the bystander"
    )
    for m in MODELS:
        D = load("genpatch10_%s_TA" % m)
        if not isinstance(D, dict):
            if os.path.exists("%s/genpatch10_%s_TA.jsonl" % (W, m)):
                print("%-5s no judgement/mismatch" % m)
            continue
        res = {}
        for arm in ("none", "patch", "selfpatch"):
            C = D[arm]
            G = sorted({k[0] for k in C})
            E = {
                x: np.array([np.mean(C[(g, x, "thwart")]) - np.mean(C[(g, x, "success")]) for g in G])
                for x in ("alex", "bob", "casey")
            }
            res[arm] = E
        n, p, s = res["none"], res["patch"], res["selfpatch"]
        dn, dp, ds = n["alex"] - n["bob"], p["alex"] - p["bob"], s["alex"] - s["bob"]
        fF = lambda a, b: F(np.mean(a), np.mean(b))
        cf = boot([dn, dp], fF)
        cs = boot([dn, ds], fF)
        cc = boot([n["casey"], p["casey"]], lambda a, b: np.mean(b) - np.mean(a))
        print(
            "%-5s E(alex,bob,casey) none %+.2f %+.2f %+.2f -> patch %+.2f %+.2f %+.2f | self-patch %+.2f %+.2f %+.2f | d_AB %+.2f -> %+.2f  F %.2f [%.2f,%.2f]  self-patch F %+.2f [%+.2f,%+.2f] | Casey change %+.2f [%+.2f,%+.2f] | goals flipped %d/%d"
            % (
                m,
                n["alex"].mean(),
                n["bob"].mean(),
                n["casey"].mean(),
                p["alex"].mean(),
                p["bob"].mean(),
                p["casey"].mean(),
                s["alex"].mean(),
                s["bob"].mean(),
                s["casey"].mean(),
                dn.mean(),
                dp.mean(),
                fF(dn, dp),
                *cf,
                fF(dn, ds),
                *cs,
                p["casey"].mean() - n["casey"].mean(),
                *cc,
                int(((dn < 0) & (dp > 0)).sum()),
                len(dn),
            )
        )


if __name__ == "__main__":
    a = sys.argv[1] if len(sys.argv) > 1 else "all"
    if a in ("depth", "all"):
        depth()
        print()
    if a in ("big", "all"):
        big()
        print()
    if a in ("three", "all"):
        three()
