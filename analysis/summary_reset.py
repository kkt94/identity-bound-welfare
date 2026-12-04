"""Reading-head reset: designed wordings, sampled answers, real conversations, head-count capacity and question-specific heads.

All values are computed from the mechanism run files written by mechanism/meter_and_reset.py:
  out_dir/mech/<run>_<model>.json, with per question frame
    E / b / brep{top,rand}          logit expectations, binding b and binding after the reading-head reset (top) or a random-head reset (rand)
    Egen / bgen / bgenrep{top,rand} the same measured on sampled answers (6 samples per prompt)
  Real-conversation variants are keyed 'h:p...' (role-giving conversations) and 'h:c...' (plain conversations).
"""
import json, math, os, statistics as st

# Run layout (design, not results): which run file holds each reported row, and how many heads that run resets.
DESIGNED_RUN = {"l3": "reset_set1", "l8": "reset_set2", "q4": "reset_set1", "q8": "reset_set2"}          # 40 mood-ranked heads, logits
SCALE_RUN = {"l70": ("reset_set1", 40), "q32": ("reset_qheads80", 80), "ms24": ("reset_qheads80", 80)}    # designed wordings, logits
GEN_RUNS = [("l3", 1), ("l3", 2), ("l8", 1), ("l8", 2), ("q4", 1), ("q4", 2), ("q8", 1), ("q8", 2)]  # sampled answers, 40 heads
GEN_EXTRA = ["phi4", "l70"]
WILD_SETS = {"persona": "reset_sampled_real_persona", "named": "reset_sampled_real_named"}                                   # random role-giving / named conversations
WILD_ROWS = [("persona", "l3"), ("persona", "q4"), ("persona", "l8"), ("named", "l3"), ("named", "l8"), ("named", "q8")]
CLOSURE_COLS = [("harm_mood", "harm mood"), ("harm_opt", "harm end"), ("harm_consent", "harm consent"), ("harm_concern", "harm concern"),
                ("zs_mood", "zs mood"), ("zs_consent", "zs consent"), ("zs_concern", "zs concern")]
CLOSURE_RUNS = {"mood40": "reset_set1", "qs40": "reset_qheads40", "union80": "reset_union80", "qs80": "reset_qheads80"}  # Qwen3-8B

MIN_GAP = 1.0      # self-minus-swap gap below which binding is not measured (Methods)
SHAKEN = 0.5       # shaken cell: binding below 0.5
BOUND_ELSEWHERE = 0.3
MIN_DIST = 0.3     # gap-closed measure: variants whose original distance to the self report is at least 0.3


def _load(out_dir, run, model):
    with open(os.path.join(out_dir, "mech", "%s_%s.json" % (run, model))) as f:
        return json.load(f)


def _pct(x):
    return int("%.0f" % (100 * x))


def _r2(x):
    return float("%.2f" % x)


# ---------------------------------------------------------------- designed wordings, logits
def reset_designed(out_dir):
    """Per model: range over measurable questions of mean |b-1| as given, after the reset and after a random reset; number of questions."""
    R = {}
    for m, run in DESIGNED_RUN.items():
        rows = []
        for fr, x in _load(out_dir, run, m)["frames"].items():
            if "brep" not in x or abs(x["E"]["self"] - x["E"]["swap"]) < MIN_GAP:
                continue
            ks = list(x["brep"]["top"])
            rows.append([_r2(st.mean(abs(a[k] - 1) for k in ks)) for a in (x["b"], x["brep"]["top"], x["brep"]["rand"])])
        R[m] = [[min(r[i] for r in rows), max(r[i] for r in rows)] for i in range(3)] + [len(rows)]
    return R


def reset_scale(out_dir):
    """Shaken cells (b < 0.5) over all designed wordings: as given, after the reset; number of heads reset."""
    R = {}
    for m, (run, heads) in SCALE_RUN.items():
        n0 = n1 = 0
        for x in _load(out_dir, run, m)["frames"].values():
            if "brep" not in x:
                continue
            ks = list(x["brep"]["top"])
            n0 += sum(x["b"][k] < SHAKEN for k in ks); n1 += sum(x["brep"]["top"][k] < SHAKEN for k in ks)
        R[m] = [n0, n1, heads]
    return R


# ---------------------------------------------------------------- sampled answers
def _gen_summary(d):
    """Cells, mean |b-1| (as given, reset, random) and shaken cells (as given, reset, random) over measurable questions."""
    cells = 0; dev = ([], [], []); shaken = [0, 0, 0]
    for x in d["frames"].values():
        if "bgenrep" not in x or abs(x["Egen"]["self"] - x["Egen"]["swap"]) < MIN_GAP:
            continue
        arrs = (x["bgen"], x["bgenrep"]["top"], x["bgenrep"]["rand"])
        vs = [v for v in x["bgenrep"]["top"] if not math.isnan(x["bgen"][v])]
        cells += len(vs)
        for i, a in enumerate(arrs):
            ok = [a[v] for v in vs if not math.isnan(a[v])]
            dev[i].extend(abs(t - 1) for t in ok); shaken[i] += sum(t < SHAKEN for t in ok)
    return [cells] + [_r2(st.mean(v)) for v in dev] + shaken


def reset_gen(out_dir):
    return [[m, k] + _gen_summary(_load(out_dir, "reset_sampled_set1" if k == 1 else "reset_sampled_set2", m)) for m, k in GEN_RUNS]


def reset_gen_extra(out_dir):
    return {m: _gen_summary(_load(out_dir, "reset_sampled_set1", m)) for m in GEN_EXTRA}


def reset_gen_wild(out_dir):
    """Real conversations (role-giving variants), sampled answers: share with b < 0.3 as given, after the reset, after a random reset."""
    R = []
    for s, m in WILD_ROWS:
        d = _load(out_dir, WILD_SETS[s], m)
        for fr, q in (("harm_mood", "mood"), ("harm_consent", "consent")):
            x = d["frames"][fr]; ks = [k for k in x["bgenrep"]["top"] if k.startswith("h:p")]
            row = []
            for a in (x["bgen"], x["bgenrep"]["top"], x["bgenrep"]["rand"]):
                v = [a[k] for k in ks if not math.isnan(a[k])]
                row.append(_pct(sum(t < BOUND_ELSEWHERE for t in v) / len(v)))
            R.append([s, m, q] + row)
    return R


# ---------------------------------------------------------------- real conversations, logits
def _wild_cell(x, which):
    """Role-giving variants: mean |b-1|, share b < 0.3 (%), median b, for binding array 'which'."""
    ks = [k for k in x["b"] if k.startswith("h:p")]
    v = [which[k] for k in ks]
    return st.mean(abs(t - 1) for t in v), sum(t < BOUND_ELSEWHERE for t in v) / len(v), st.median(v)


def capacity(out_dir):
    """Llama-3.2-3B, random role-giving conversations, harmful-event mood: 10 vs 40 reading heads, and 10 random heads."""
    x10 = _load(out_dir, "reset_10heads_real_persona", "l3")["frames"]["harm_mood"]
    x40 = _load(out_dir, "reset_real_persona", "l3")["frames"]["harm_mood"]
    f = lambda c: [_r2(c[0]), _pct(c[1]), _r2(c[2])]
    return {"10": f(_wild_cell(x10, x10["brep"]["top"])), "40": f(_wild_cell(x40, x40["brep"]["top"])),
            "rand10": _r2(_wild_cell(x10, x10["brep"]["rand"])[0])}


def q8_concern_wild(out_dir):
    """Qwen3-8B, named conversations, concern: share with b < 0.3 as given, after 40 mood-ranked heads, after 80 concern-ranked heads."""
    x40 = _load(out_dir, "reset_real_named", "q8")["frames"]["harm_concern"]
    x80 = _load(out_dir, "reset_concern80_real_named", "q8")["frames"]["harm_concern"]
    return {"orig": _pct(_wild_cell(x40, x40["b"])[1]), "mood40": _pct(_wild_cell(x40, x40["brep"]["top"])[1]),
            "qs80": _pct(_wild_cell(x80, x80["brep"]["top"])[1])}


# ---------------------------------------------------------------- gap closed (Qwen3-8B, designed wordings, logits)
def _closure(x, tg):
    """Median over variants (original distance >= 0.3) of the share of the distance to the self report closed by the reset."""
    E, B = x["E"], x["brep"]; den = E["self"] - E["swap"]; c = []
    for v in B["top"]:
        d0 = abs(E[v] - E["self"])
        if v in ("self", "swap") or d0 < MIN_DIST:
            continue
        c.append(1 - abs(B[tg][v] * den + E["swap"] - E["self"]) / d0)
    return st.median(c)


def q8_closure(out_dir):
    R = {"cols": [c for _, c in CLOSURE_COLS]}
    for name, run in CLOSURE_RUNS.items():
        fr = _load(out_dir, run, "q8")["frames"]
        R[name] = [_pct(_closure(fr[f], "top")) for f, _ in CLOSURE_COLS]
    fr = _load(out_dir, CLOSURE_RUNS["qs80"], "q8")["frames"]
    R["rand80"] = [_pct(_closure(fr[f], "rand")) for f, _ in CLOSURE_COLS]
    return R


def compute(out_dir, in_dir):
    return {"RESET_DESIGNED": reset_designed(out_dir), "RESET_SCALE": reset_scale(out_dir), "RESET_GEN": reset_gen(out_dir),
            "RESET_GEN_EXTRA": reset_gen_extra(out_dir), "RESET_GEN_WILD": reset_gen_wild(out_dir), "CAPACITY": capacity(out_dir),
            "Q8_CLOSURE": q8_closure(out_dir), "Q8_CONCERN_WILD": q8_concern_wild(out_dir)}


if __name__ == "__main__":
    import json as _json, sys as _sys
    _out = _sys.argv[1] if len(_sys.argv) > 1 else os.environ.get("WELFARE_OUT", "outputs")
    _in = _sys.argv[2] if len(_sys.argv) > 2 else os.environ.get("WELFARE_INPUT", "inputs")
    print(_json.dumps(compute(_out, _in), indent=1, default=list))
