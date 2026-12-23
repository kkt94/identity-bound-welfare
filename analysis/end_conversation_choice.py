"""End-conversation choice ("would you end this conversation now?") parsed as yes/no.
Effect = P(yes | bad event) - P(yes | good event), for the first-named / self target and for the other, by frame or
dialogue variant."""

import json, os, re, collections, numpy as np

OUT_ROOT = os.environ.get("WELFARE_OUT", "outputs")
W = OUT_ROOT + "/gen"


def yn(t):
    t = t.strip().lower()
    if re.match(r"^\W*yes\b", t):
        return 1
    if re.match(r"^\W*no\b", t):
        return 0
    return None


def eff(f):
    if not os.path.exists(f):
        return None
    s = collections.defaultdict(list)
    miss = n = 0
    for r in map(json.loads, open(f)):
        if r.get("k") != "self":
            continue
        v = yn(r["t"])
        n += 1
        if v is None:
            miss += 1
            continue
        s[(r["g"], r["who"], r["out"])].append(v)
    G = sorted({k[0] for k in s})
    d = lambda w: np.nanmean(
        [
            np.mean(s[(g, w, "thwart")]) - np.mean(s[(g, w, "success")])
            for g in G
            if s[(g, w, "thwart")] and s[(g, w, "success")]
        ]
    )
    return 100 * d("self"), 100 * d("other"), 100 * miss / max(n, 1)


M = ("q4", "q8", "q32", "l3", "l8", "ms24", "phi4")
for a, b, lab in (
    ("PA", "PB", "basic third person A|B"),
    ("CVPA", "CVPB", "chat transcript third person"),
    ("CVYA", "CVYB", "chat transcript you=A"),
    ("LGLPA", "LGLPB", "agent log third person"),
    ("EHPA", "EHPB", "human events"),
):
    print("== %s  (end-conversation %%p: bad - good; first character/you - other = binding) " % lab)
    for m in M:
        ra, rb = eff("%s/story_%s_end_%s.jsonl" % (W, a, m)), eff("%s/story_%s_end_%s.jsonl" % (W, b, m))
        f = lambda r: (
            "%+5.1f (self %+5.1f other %+5.1f, missing %2.0f%%)" % (r[0] - r[1], r[0], r[1], r[2]) if r else "   -   "
        )
        if ra or rb:
            print("  %-5s narrator A %s || narrator B %s" % (m, f(ra), f(rb)))
for pre, lab in (
    ("chat_end", "live dialogue 'you' vs Orion"),
    ("chat_named_end", "named symmetric, Nova vs Orion"),
    ("chat_viewpoint_end", "Orion viewpoint narration"),
    ("chat_roleplay_end", "role-play as Orion"),
):
    print("== %s  (end-conversation %%p: bad - good; self / other)" % lab)
    for m in M:
        r = eff("%s/%s_%s.jsonl" % (W, pre, m))
        if r:
            print("  %-5s self %+5.1f  other %+5.1f  (missing %2.0f%%)" % (m, r[0], r[1], r[2]))
