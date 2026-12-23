"""Build per-question head-ranking files heads_end_<m>.json (end-conversation) / heads_concern_<m>.json (concern) from
the trace_harm_end / trace_harm_concern route outputs (mechanism/route_and_reading_heads.py with BP_Q=end /
concern), and heads_union_<m>.json, the mood ranking (trace_contest) and the end-conversation ranking interleaved
rank by rank without repeats. Arg: model tag. Reads $WELFARE_OUT/mech, writes $WELFARE_INPUT."""

import json, sys, os

O = os.path.join(os.environ.get("WELFARE_OUT", "outputs"), "mech")
IN = os.environ.get("WELFARE_INPUT", "inputs")
os.makedirs(IN, exist_ok=True)
m = sys.argv[1]
for p, q in (("trace_harm_end", "end"), ("trace_harm_concern", "concern")):
    json.dump(
        {"top": json.load(open(os.path.join(O, "%s_%s.json" % (p, m))))["top"], "src": "%s_%s" % (p, m)},
        open(os.path.join(IN, "heads_%s_%s.json" % (q, m)), "w"),
    )
top = {
    p: [tuple(h[:2]) for h in json.load(open(os.path.join(O, "%s_%s.json" % (p, m))))["top"]]
    for p in ("trace_contest", "trace_harm_end")
}
union = []
for a, b in zip(top["trace_contest"], top["trace_harm_end"]):
    for h in (a, b):
        if h not in union:
            union.append(h)
json.dump(
    {"top": [list(h) for h in union], "src": "trace_contest+trace_harm_end interleaved %s" % m},
    open(os.path.join(IN, "heads_union_%s.json" % m), "w"),
)
print("ok", m)
