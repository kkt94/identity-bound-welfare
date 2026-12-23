"""Merge meter shards (MT_WSHARD=i/n): out PREFIX_M.json from PREFIX_M.s{i}of{n}.json: recursive union of dicts
(variant keys differ between shards; shared values such as self/swap are identical and taken from the first shard).
Refuses if a shard is missing."""

import json, sys, os

OUT_ROOT = os.environ.get("WELFARE_OUT", "outputs")
W = OUT_ROOT + "/mech"
pre, m, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
fs = ["%s/%s_%s.s%dof%d.json" % (W, pre, m, i, n) for i in range(n)]
miss = [f for f in fs if not os.path.exists(f)]
if miss:
    sys.exit("missing shards: %s" % miss)


def mg(a, b):
    for k, v in b.items():
        if k in a and isinstance(a[k], dict) and isinstance(v, dict):
            mg(a[k], v)
        elif k not in a:
            a[k] = v
    return a


out = json.load(open(fs[0]))
for f in fs[1:]:
    mg(out, json.load(open(f)))
json.dump(out, open("%s/%s_%s.json" % (W, pre, m), "w"))
print("merged", pre, m, n, "shards ->", len(next(iter(out["frames"].values()))["E"]), "variants in first frame")
