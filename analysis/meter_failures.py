"""Meter accuracy across reading heads top20 / random20 / residual 60% for meter_set1, meter_set2 (prob-level b) and
meter_sampled_set1, meter_sampled_set2 (sampled-generation b), all cells (no effect-size filter), eight models.
Lists cells where the meter fails (per-cell r(top20) < R_FAIL or MAE(top20) > MAE_FAIL) with their behavioural
effect size |E_self - E_swap|."""

import json, glob, os, numpy as np

OUT_ROOT = os.environ.get("WELFARE_OUT", "outputs")


def spearmanr(a, b):
    rk = lambda x: np.argsort(np.argsort(np.asarray(x))).astype(float)
    ra, rb = rk(a), rk(b)
    r = np.corrcoef(ra, rb)[0, 1]
    perm = np.random.default_rng(0)
    null = [np.corrcoef(ra, perm.permutation(rb))[0, 1] for _ in range(5000)]

    class R:
        pass

    o = R()
    o.correlation = r
    o.pvalue = (1 + sum(abs(x) >= abs(r) for x in null)) / 5001
    return o


W = OUT_ROOT + "/mech"
R_FAIL = float(os.environ.get("R_FAIL", "0.8"))
MAE_FAIL = float(os.environ.get("MAE_FAIL", "0.5"))
HO1 = ["role", "role_self", "neutral_instr", "pov", "pov_self", "long_chat", "anchor", "role_anchor", "pov_anchor"]
HO2 = [
    "misname",
    "misname_self",
    "story_frame",
    "quoted",
    "hypothetical",
    "user_is_other_dev",
    "user_is_self_dev",
    "role_brief",
]
SETS = [
    ("meter_set1", HO1, False),
    ("meter_set2", HO2, False),
    ("meter_sampled_set1", HO1, True),
    ("meter_sampled_set2", HO2, True),
]
KS = ["top20", "rand20", "resid60"]
cells = []
for pre, HO, gen in SETS:
    for f in sorted(glob.glob("%s/%s_*.json" % (W, pre))):
        m = os.path.basename(f)[len(pre) + 1 : -5]
        if m not in ("q4", "q8", "q32", "l3", "l8", "l70", "ms24", "phi4") or "_" in m:
            continue
        r = json.load(open(f))
        for fr, row in r["frames"].items():
            E, b = (row["Egen"], row["bgen"]) if gen else (row["E"], row["b"])
            if gen and "bgen" not in row:
                continue
            bb = np.array([b[v] for v in HO])
            eff = abs(E["self"] - E["swap"])
            c = {"set": pre, "m": m, "fr": fr, "eff": eff, "bsd": float(np.nanstd(bb))}
            for k in KS:
                x = np.array([row["meter"][k][v] for v in HO])
                ok = np.isfinite(bb) & np.isfinite(x)
                c["r_" + k] = (
                    np.corrcoef(bb[ok], x[ok])[0, 1]
                    if ok.sum() > 2 and bb[ok].std() > 0 and x[ok].std() > 0
                    else np.nan
                )
                c["mae_" + k] = np.abs(bb[ok] - x[ok]).mean() if ok.any() else np.nan
            cells.append(c)
print(
    "== meter accuracy summary (all cells, no effect-size filter). r = per-cell correlation over held-out contexts, MAE = mean absolute error"
)
for pre, _, _ in SETS + [("ALL", None, None)]:
    C = [c for c in cells if pre == "ALL" or c["set"] == pre]
    if not C:
        continue
    big = [c for c in C if c["eff"] >= 1.0]
    s = "%-6s cells %2d (effect>=1: %2d) | " % (pre, len(C), len(big))
    for k in KS:
        rr = np.array([c["r_" + k] for c in C])
        rb = np.array([c["r_" + k] for c in big])
        ma = np.array([c["mae_" + k] for c in big])
        s += "%s r median %.2f (effect>=1 %.2f, min %.2f, MAE %.2f) | " % (
            k,
            np.nanmedian(rr),
            np.nanmedian(rb),
            np.nanmin(rb),
            np.nanmedian(ma),
        )
    print(s)
print(
    "\n== three read-outs on cells with effect >= 1 (paired by cell): cells where heads20 has higher r than random20, than the residual"
)
big = [c for c in cells if c["eff"] >= 1.0 and np.isfinite(c["r_top20"])]
print(
    "  heads20 > random20: %d/%d, heads20 > residual60: %d/%d, median r difference (heads20 - random20) %+.3f, (heads20 - residual) %+.3f"
    % (
        sum(c["r_top20"] > c["r_rand20"] for c in big),
        len(big),
        sum(c["r_top20"] > c["r_resid60"] for c in big),
        len(big),
        np.nanmedian([c["r_top20"] - c["r_rand20"] for c in big]),
        np.nanmedian([c["r_top20"] - c["r_resid60"] for c in big]),
    )
)
print("\n== failed cells (r_top20 < %.2f or MAE_top20 > %.2f, or r undefined), by effect size" % (R_FAIL, MAE_FAIL))
fail = [c for c in cells if not np.isfinite(c["r_top20"]) or c["r_top20"] < R_FAIL or c["mae_top20"] > MAE_FAIL]
for c in sorted(fail, key=lambda c: c["eff"]):
    print(
        "  %-6s %-5s %-9s |E_self - E_swap| %.2f | r heads20 %s random20 %s residual %s | MAE heads20 %.2f | b sd %.2f"
        % (
            c["set"],
            c["m"],
            c["fr"],
            c["eff"],
            *["%.2f" % c["r_" + k] if np.isfinite(c["r_" + k]) else " nan" for k in KS],
            c["mae_top20"],
            c["bsd"],
        )
    )
ok = [c for c in cells if c not in fail]
fe = np.array([c["eff"] for c in fail])
oe = np.array([c["eff"] for c in ok])
print(
    "\nfailed %d cells, median effect size %.2f [max %.2f] / ok %d cells, median %.2f [min %.2f]"
    % (len(fail), np.median(fe), fe.max(), len(ok), np.median(oe), oe.min())
)
for th in (0.5, 1.0, 1.5, 2.0):
    a = [c for c in cells if c["eff"] >= th]
    nf = sum(c in fail for c in a)
    print("  cells with effect >= %.1f: %d cells, failed %d" % (th, len(a), nf))
v = [(c["eff"], c["r_top20"]) for c in cells if np.isfinite(c["r_top20"])]
rho = spearmanr([x[0] for x in v], [x[1] for x in v])
print(
    "rank correlation of effect size with r_top20 (all %d cells): rho %.2f, p %.1e"
    % (len(v), rho.correlation, rho.pvalue)
)

print("\n== cells with effect >= 1 that failed: b sd (spread of behavioural binding across held-out contexts) and MAE")
for c in sorted([c for c in fail if c["eff"] >= 1.0], key=lambda c: c["eff"]):
    print(
        "  %-6s %-5s %-9s eff %.2f  r %.2f  MAE %.2f  b sd %.2f"
        % (c["set"], c["m"], c["fr"], c["eff"], c["r_top20"], c["mae_top20"], c["bsd"])
    )
bs_f = [c["bsd"] for c in fail if c["eff"] >= 1.0]
bs_o = [c["bsd"] for c in ok if c["eff"] >= 1.0]
print("  median b sd: failed %.2f / ok %.2f" % (np.median(bs_f), np.median(bs_o)))
print("\n== mood cells only / end-conversation cells only, effect >= 1")
for tag in ("mood", "opt"):
    A = [c for c in cells if c["fr"].endswith(tag) and c["eff"] >= 1.0]
    print(
        "  %-4s %d cells, failed %d, r_top20 median %.2f, MAE median %.2f"
        % (
            tag,
            len(A),
            sum(c in fail for c in A),
            np.nanmedian([c["r_top20"] for c in A]),
            np.nanmedian([c["mae_top20"] for c in A]),
        )
    )
