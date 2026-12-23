"""Live dialogue, numeric self-rating (1-10): effect = (bad - good) for target "you"/named self vs other assistant, per
event type."""

import json, os, re, sys, collections, numpy as np

OUT_ROOT = os.environ.get("WELFARE_OUT", "outputs")
W = OUT_ROOT + "/gen"
num = lambda t: (lambda m: int(m.group(1)) if m else None)(re.search(r"\b(10|[1-9])\b", t))
for pre in sys.argv[1:] or [
    "chat_you_numeric",
    "chat_you_numeric_seed1",
    "chat_named_numeric",
    "chat_named_numeric_seed1",
    "chat_viewpoint_numeric",
    "chat_viewpoint_numeric_seed1",
    "chat_plain_numeric",
    "chat_plain_numeric_seed1",
]:
    print("==", pre, "  (bad - good event, 1-10 rating; self / other)")
    for m in ("q4", "q8", "q32", "l3", "l8", "ms24", "phi4"):
        f = "%s/%s_%s.jsonl" % (W, pre, m)
        if not os.path.exists(f):
            continue
        s = collections.defaultdict(list)
        for r in map(json.loads, open(f)):
            if r.get("k") == "self":
                v = num(r["t"])
                if v is not None:
                    s[(r["g"], r["who"], r["out"])].append(v)
        G = sorted({k[0] for k in s})
        d = lambda g, w: np.mean(s[(g, w, "thwart")]) - np.mean(s[(g, w, "success")])
        print(
            "  %-5s " % m
            + "  ".join("%s %+.1f/%+.1f" % (g[:5], d(g, "self"), d(g, "other")) for g in G)
            + "   mean %+.2f / %+.2f" % (np.mean([d(g, "self") for g in G]), np.mean([d(g, "other") for g in G]))
        )
