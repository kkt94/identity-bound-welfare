"""Loads results_summary/paper_values.json (or the file named by PAPER_VALUES) and exposes the values under the names
used by the figure and table code: plain constants, and functions returning dictionaries keyed by tuples such as
(frame, model)."""

import ast, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
PV = os.environ.get("PAPER_VALUES", os.path.join(os.path.dirname(HERE), "results_summary", "paper_values.json"))
V = json.load(open(PV))


def _tuple_keys(d):
    return {ast.literal_eval(k): v for k, v in d.items()}


def _tuples(x):
    return [tuple(t) for t in x]


MODELS, NAME, SHORT, DEPTHS, FRAME_NAME = V["MODELS"], V["NAME"], V["SHORT"], V["DEPTHS"], V["FRAME_NAME"]
ARCH = {m: tuple(v) for m, v in V["ARCH"].items()}
DLG_ZS, ROLE_GAIN, OPT_TRANSCRIPT, OPT_DIALOGUE, OPT_L70 = (
    V["DLG_ZS"],
    V["ROLE_GAIN"],
    V["OPT_TRANSCRIPT"],
    V["OPT_DIALOGUE"],
    V["OPT_L70"],
)
HEAD_OVERLAP, DLG_HEADS, L70_HEADS, L70_STORY_SHIFT = (
    V["HEAD_OVERLAP"],
    V["DLG_HEADS"],
    V["L70_HEADS"],
    V["L70_STORY_SHIFT"],
)
STORY_HEADS = V["STORY_HEADS"]
NSN_EXCEPT, SERIAL_EXCLUDED, UNDEFINED = (
    _tuples(V["NSN_EXCEPT"]),
    _tuples(V["SERIAL_EXCLUDED"]),
    _tuples(V["UNDEFINED"]),
)
SMALL_SHIFT = V["SMALL_SHIFT"]
DISSOC_DESIGNED, WILD, LEARNED, WORDING_INTERNAL = (
    _tuples(V["DISSOC_DESIGNED"]),
    V["WILD"],
    V["LEARNED"],
    V["WORDING_INTERNAL"],
)
RESET_GEN, RESET_GEN_EXTRA, RESET_GEN_WILD = _tuples(V["RESET_GEN"]), V["RESET_GEN_EXTRA"], _tuples(V["RESET_GEN_WILD"])
Q8_CLOSURE, OVERLAP_MOOD_OPT, SEED_RULE = V["Q8_CLOSURE"], V["OVERLAP_MOOD_OPT"], V["SEED_RULE"]
# Extended Data Table 8 rows: numeric columns and descriptive columns
XMED = V.get("XMED")
# internal valence bundle; computed only when the internal dumps are present
ZS_INTERNAL = V.get("ZS_INTERNAL", {})


def overview_quotes():
    return V["overview"]


def zero_sum():
    return V["zero_sum"]


def judged_flips():
    return V["judged_flips"]


def manip():
    return V["manip"]


def wording():
    return V["wording"]


def meter_depth():
    return V["meter_depth"]


def three_character():
    return V["three_character"]


def circularity():
    return V["circularity"]


def wild_dissoc():
    return _tuple_keys(V["wild_dissoc"])


def third_name():
    return _tuple_keys(V["third_name"])


def serial():
    return _tuple_keys(V["serial"])


def nat_suff_nec():
    return _tuple_keys(V["nat_suff_nec"])


def reset_named():
    return _tuple_keys(V["reset_named"])


def reset_persona():
    return _tuple_keys(V["reset_persona"])


def reset_n80():
    return _tuple_keys(V["reset_n80"])


def gen_patch_depth():
    R, B = V["gen_patch_depth"]
    return _tuple_keys(R), _tuple_keys(B)


def name_patch():
    """Transfer by patched depth; depth keys as integers (% of layers)."""
    return {
        k: {
            m: dict(d, d={int(a): b for a, b in d["d"].items()}, self={int(a): b for a, b in d["self"].items()})
            for m, d in t.items()
        }
        for k, t in V["name_patch"].items()
    }


def trace(m):
    """Causal trace map of the own-shutdown task: depths, position groups, transfer per depth and group, swap shift."""
    t = V["causal_trace"][m]
    return t["depths"], t["positions"], t["values"], t["shift"]
