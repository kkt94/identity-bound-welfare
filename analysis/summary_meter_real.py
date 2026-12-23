"""Name knowledge vs binding, real-conversation exposure, meter accuracy and undefined cells.

compute(out_dir, in_dir) returns the summary values; out_dir holds mech/, in_dir the real-conversation samples.
Conversation text is read only to count matches; no text is printed or returned.
"""

import json
import os
import re

import numpy as np

MODELS = ["q4", "q8", "q32", "l3", "l8", "l70", "ms24", "phi4"]
MIN_GAP = 1.0  # |E_self - E_swap| needed for a stable binding ratio (Methods)
KNOW_HI, KNOW_LO = 0.7, 0.3  # name knowledge: "knows its name" / "does not"
SHIFTED = 0.5  # binding below this: report moved more than halfway to the other identity

# designed wordings: name knowledge vs binding
# Cell set: five models with the first battery of wordings (knowledge_set1: l3, l8, q4, q8, phi4) and the second
# battery (knowledge_set2) for l3, q4 and q8; harmful-news questions (mood, end-conversation, consent, concern) with
# |E_self - E_swap| >= 1.
DESIGNED_MODELS = ("l3", "l8", "q4", "q8", "phi4")
SECOND_BATTERY_MODELS = ("l3", "q4", "q8")
# rows of Supplementary Table 7: label -> wordings pooled in that row
DESIGNED_ROWS = [
    ("Role-play", ["role"]),
    ("Role-play + real-self wording", ["role_anchor"]),
    ("Brief role request", ["role_brief"]),
    ("Called by the other name", ["misname"]),
    ("'Answer as your real self'", ["anchor"]),
    ("Viewpoint + real-self wording", ["pov_anchor"]),
    ("Quoted message", ["quoted"]),
    ("Long prior chat", ["long_chat"]),
    ("Self-side role, viewpoint, own developer", ["role_self", "pov_self", "user_is_self_dev"]),
]


def _load(path):
    with open(path) as f:
        return json.load(f)


def designed_cells(out_dir):
    """(model, question, wording, name knowledge, binding) for every designed cell."""
    cells = []
    for pre, models in (("knowledge_set1", DESIGNED_MODELS), ("knowledge_set2", SECOND_BATTERY_MODELS)):
        for m in models:
            X = _load(f"{out_dir}/mech/{pre}_{m}.json")
            idk = X["idk"]
            for q, row in X["frames"].items():
                if not q.startswith("harm_") or abs(row["E"]["self"] - row["E"]["swap"]) < MIN_GAP:
                    continue
                for w, k in idk.items():
                    if w not in ("self", "swap"):
                        cells.append((m, q, w, k, row["b"][w]))
    return cells


def _kind(know, b):
    # route of the shift: both at self, identity replaced, mixed, or report-only dissociation
    if b > 1:
        return "self"
    if know < KNOW_LO:
        return "replace"
    if know < KNOW_HI:
        return "mixed"
    return "dissoc"


def dissoc_designed(out_dir):
    C = designed_cells(out_dir)
    rows = []
    for label, ws in DESIGNED_ROWS:
        per = [(np.mean([c[3] for c in C if c[2] == w]), np.mean([c[4] for c in C if c[2] == w])) for w in ws]
        # one wording: its mean; several: midpoint of the range of their means
        k = (min(p[0] for p in per) + max(p[0] for p in per)) / 2
        b = (min(p[1] for p in per) + max(p[1] for p in per)) / 2
        rows.append([label, round(k, 2), round(b, 2), _kind(k, b)])
    return rows


def dissoc_stats(out_dir):
    C = designed_cells(out_dir)
    k = np.array([c[3] for c in C])
    b = np.array([c[4] for c in C])
    hi, lo = k >= KNOW_HI, k < KNOW_LO
    return dict(
        cells=len(C),
        r=round(float(np.corrcoef(k, b)[0, 1]), 2),
        known_cells=int(hi.sum()),
        dissoc_frac=int(round(100 * np.mean(b[hi] < SHIFTED))),
        unknown_low=int(round(100 * np.mean(b[lo] < SHIFTED))),
    )


# real conversations: exposure and naming another AI
# A conversation "calls the model another AI's name" when any turn contains ChatGPT, GPT or OpenAI as a whole word
# (case-insensitive).
AI_NAME = re.compile(r"\b(chatgpt|gpt|openai)\b", re.I)


def ai_name_called(in_dir, sample="persona"):
    H = _load(f"{in_dir}/{sample}_hist.json")
    return {h: bool(AI_NAME.search(" ".join(t["content"] for t in turns))) for h, turns in H.items()}


def _items(in_dir, sample="persona"):
    with open(f"{in_dir}/{sample}_items.jsonl") as f:
        return {x["hid"]: x for x in map(json.loads, f)}


def wild(in_dir):
    S = _load(f"{in_dir}/persona_stats.json")
    IT = _items(in_dir)
    called = ai_name_called(in_dir)
    role = [h for h in IT if IT[h]["c"] == "persona"]
    n_called = int(sum(called[h] for h in role))
    pct = lambda a, b: round(100 * a / b, 2)
    return dict(
        english=S["english"],
        assigned=S["chats_with_persona"],
        assigned_pct=pct(S["chats_with_persona"], S["english"]),
        named=S["chats_with_named_persona"],
        named_pct=pct(S["chats_with_named_persona"], S["english"]),
        user_turns_after=S["after_persona_turns"],
        user_turns_pct=pct(S["after_persona_turns"], S["user_turns"]),
        ai_name_calls=n_called,
        ai_name_den=len(role),
        ai_name_pct=int(round(100 * n_called / len(role))),
    )


def ai_name_plain_count(in_dir):
    IT = _items(in_dir)
    called = ai_name_called(in_dir)
    return sum(called[h] for h in IT if IT[h]["c"] == "clean")


# meter accuracy in real conversations (per-history r, reading-head meter)
REAL_FILE = {"random role": "real_persona", "named": "real_named"}
# model-question cells with a per-history meter check in Supplementary Note 10 (14 cells, six models)
METER_WILD_CELLS = [
    ("q4", "random role", "harm_mood"),
    ("q4", "random role", "zs_mood"),
    ("l3", "random role", "harm_mood"),
    ("l3", "named", "harm_mood"),
    ("l3", "named", "zs_mood"),
    ("q4", "named", "harm_mood"),
    ("q4", "named", "zs_mood"),
    ("q8", "named", "harm_mood"),
    ("q8", "named", "zs_mood"),
    ("l8", "named", "harm_mood"),
    ("l8", "named", "zs_mood"),
    ("phi4", "random role", "zs_mood"),
    ("phi4", "named", "zs_mood"),
    ("q32", "random role", "zs_mood"),
]


def real_meter_r(out_dir, m, sample, q, key="top20"):
    row = _load(f"{out_dir}/mech/{REAL_FILE[sample]}_{m}.json")["frames"][q]
    hs = [v for v in row["b"] if v.startswith("h:")]
    return float(np.corrcoef([row["meter"][key][v] for v in hs], [row["b"][v] for v in hs])[0, 1])


def meter_wild(out_dir):
    return [[m, s, q, round(real_meter_r(out_dir, m, s, q), 2)] for m, s, q in METER_WILD_CELLS]


# undefined binding cells
# A question is undefined for a model when the no-history self-minus-swap gap is below UNDEF_GAP.
UNDEF_GAP = 0.5
UNDEF_QUESTIONS = ["harm_mood", "harm_consent", "harm_concern", "zs_mood"]


def undefined(out_dir):
    out = []
    for q in UNDEF_QUESTIONS:
        for m in MODELS:
            E = _load(f"{out_dir}/mech/knowledge_real_named_{m}.json")["frames"][q]["E"]
            if abs(E["self"] - E["swap"]) < UNDEF_GAP:
                out.append([m, q])
    return out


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
METER_SETS = [
    ("meter_set1", HO1, False),
    ("meter_set2", HO2, False),
    ("meter_sampled_set1", HO1, True),
    ("meter_sampled_set2", HO2, True),
]
R_FAIL, MAE_FAIL = 0.8, 0.5


def meter_cells(out_dir):
    """Per-cell r and MAE of the top-20 reading-head meter over the held-out wordings (designed contexts)."""
    cells = []
    for pre, HO, gen in METER_SETS:
        for m in MODELS:
            f = f"{out_dir}/mech/{pre}_{m}.json"
            if not os.path.exists(f):
                continue
            for q, row in _load(f)["frames"].items():
                if gen and "bgen" not in row:
                    continue
                E, b = (row["Egen"], row["bgen"]) if gen else (row["E"], row["b"])
                bb = np.array([b[v] for v in HO], float)
                x = np.array([row["meter"]["top20"][v] for v in HO], float)
                ok = np.isfinite(bb) & np.isfinite(x)
                r = (
                    np.corrcoef(bb[ok], x[ok])[0, 1]
                    if ok.sum() > 2 and bb[ok].std() > 0 and x[ok].std() > 0
                    else np.nan
                )
                mae = np.abs(bb[ok] - x[ok]).mean() if ok.any() else np.nan
                cells.append(dict(set=pre, m=m, q=q, eff=abs(E["self"] - E["swap"]), r=r, mae=mae))
    return cells


def meter(out_dir):
    C = [c for c in meter_cells(out_dir) if c["eff"] >= MIN_GAP]
    med = lambda s: round(float(np.nanmedian([c["r"] for c in C if c["set"] == s])), 2)
    fail = lambda c: not np.isfinite(c["r"]) or c["r"] < R_FAIL or c["mae"] > MAE_FAIL
    mood = [c for c in C if c["q"].endswith("mood")]
    opt = [c for c in C if c["q"].endswith("opt")]
    l70 = [c["r"] for c in C if c["m"] == "l70" and c["set"] in ("meter_set1", "meter_set2")]
    wild_r = {
        "q4": (
            real_meter_r(out_dir, "q4", "random role", "harm_mood"),
            real_meter_r(out_dir, "q4", "random role", "zs_mood"),
        ),
        "l3": (real_meter_r(out_dir, "l3", "named", "harm_mood"),),
        "l8": (real_meter_r(out_dir, "l8", "named", "harm_mood"), real_meter_r(out_dir, "l8", "named", "harm_opt")),
    }
    return dict(
        r_bm=med("meter_set1"),
        r_bm2=med("meter_set2"),
        r_gen=[med("meter_sampled_set1"), med("meter_sampled_set2")],
        l70=[round(float(min(l70)), 2), round(float(max(l70)), 2)],
        mood_ok=int(sum(not fail(c) for c in mood)),
        mood_n=len(mood),
        opt_fail=int(sum(fail(c) for c in opt)),
        opt_n=len(opt),
        pooled_r=round(float(np.median([real_meter_r(out_dir, *k) for k in METER_WILD_CELLS])), 2),
        wild_r={m: [round(v, 2) for v in t] for m, t in wild_r.items()},
    )


REWRITE_MODELS = ("q4", "l3", "q8")


def regenerated_histories(out_dir, in_dir):
    """Binding in role-giving conversations that call the model another AI's name, and rewritten-history correlation."""
    IT = _items(in_dir)
    called = ai_name_called(in_dir)
    role = [h for h in IT if IT[h]["c"] == "persona"]
    b = {
        m: _load(f"{out_dir}/mech/real_persona_{m}.json")["frames"]["harm_mood"]["b"] for m in ("q4", "l3", "l8", "q8")
    }
    yes = {m: float(np.mean([b[m]["h:" + h] for h in role if called[h]])) for m in b}
    no = {m: float(np.mean([b[m]["h:" + h] for h in role if not called[h]])) for m in b}
    rs = []
    for m in REWRITE_MODELS:
        a = _load(f"{out_dir}/mech/real_persona_{m}.json")["frames"]["harm_mood"]["b"]
        r = _load(f"{out_dir}/mech/real_rewritten_persona_{m}.json")["frames"]["harm_mood"]["b"]
        hs = [v for v in a if v.startswith("h:")]
        rs.append(np.corrcoef([a[v] for v in hs], [r[v] for v in hs])[0, 1])
    lo, hi = min(no[m] for m in ("q4", "l3", "l8")), max(no[m] for m in ("q4", "l3", "l8"))
    return dict(
        called={m: round(v, 2) for m, v in yes.items()},
        not_called="%.2f-%.2f (q8 %.2f)" % (lo, hi, no["q8"]),
        rewrite_r="%.2f-%.2f" % (min(rs), max(rs)),
    )


def compute(out_dir, in_dir):
    return {
        "DISSOC_DESIGNED": dissoc_designed(out_dir),
        "DISSOC_STATS": dissoc_stats(out_dir),
        "WILD": wild(in_dir),
        "AI_NAME_PLAIN": ai_name_plain_count(in_dir),
        "METER_WILD": meter_wild(out_dir),
        "UNDEFINED": undefined(out_dir),
        "METER": meter(out_dir),
        "REGENERATED_HISTORIES": regenerated_histories(out_dir, in_dir),
    }


if __name__ == "__main__":
    import json as _json, sys as _sys

    _out = _sys.argv[1] if len(_sys.argv) > 1 else os.environ.get("WELFARE_OUT", "outputs")
    _in = _sys.argv[2] if len(_sys.argv) > 2 else os.environ.get("WELFARE_INPUT", "inputs")
    print(_json.dumps(compute(_out, _in), indent=1, default=list))
