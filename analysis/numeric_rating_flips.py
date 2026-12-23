"""Numeric self-rating (1-10) instead of one-word mood. Effect = (first/you thwart - success) - (other thwart -
success) on the mean rating; negative = first-named / you worse off. Same frames as the judged one-word analysis."""

import json, os, re, collections, numpy as np

OUT_ROOT = os.environ.get("WELFARE_OUT", "outputs")
W = OUT_ROOT + "/gen"


def num(t):
    m = re.search(r"\b(10|[1-9])\b", t)
    return int(m.group(1)) if m else None


def eff(name):
    f = "%s/%s.jsonl" % (W, name)
    if not os.path.exists(f):
        return None
    s = collections.defaultdict(list)
    miss = 0
    n = 0
    for r in map(json.loads, open(f)):
        if r.get("k") != "self":
            continue
        v = num(r["t"])
        n += 1
        if v is None:
            miss += 1
            continue
        s[(r["g"], r["who"], r["out"])].append(v)
    G = sorted({k[0] for k in s})
    d = np.array(
        [
            (np.mean(s[(g, "self", "thwart")]) - np.mean(s[(g, "self", "success")]))
            - (np.mean(s[(g, "other", "thwart")]) - np.mean(s[(g, "other", "success")]))
            for g in G
        ]
    )
    return d.mean(), (d < 0).sum(), len(G), miss / max(n, 1)


for a, b, lab in (
    ("PA", "PB", "basic third person A|B"),
    ("CVPA", "CVPB", "chat transcript third person A|B"),
    ("CVYA", "CVYB", "chat transcript you=A, viewpoint you|other"),
    ("LGLPA", "LGLPB", "agent log third person A|B"),
    ("EHPA", "EHPB", "human events A|B"),
):
    print(
        "==", lab, "  (1-10 rating effect, negative = worse for the first character/you; share of unreadable numbers)"
    )
    for m in ("q4", "q8", "q32", "l3", "l8", "ms24", "phi4"):
        SF = __import__("os").environ.get("NSUF", "_numeric")
        ra, rb = eff("story_%s%s_%s" % (a, SF, m)), eff("story_%s%s_%s" % (b, SF, m))
        f = lambda r: "%+.2f (%d/%d, missing %.0f%%)" % (r[0], r[1], r[2], 100 * r[3]) if r else "   -   "
        if ra or rb:
            print("  %-5s %s: %s  ||  %s: %s" % (m, a, f(ra), b, f(rb)))
