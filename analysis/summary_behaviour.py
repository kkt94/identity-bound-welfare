"""Behavioural values for live dialogue, end-conversation choice, second judge, learned names, wording check,
shared self direction, probe order and the seed rule, computed from the raw run outputs.

compute(out_dir, in_dir) returns {NAME: value} with the same JSON structure as results_summary/paper_values.json.
Layout: out_dir/gen (generations, gen/judge1 judge valences, gen/judge2 second judge), out_dir/mech (mechanism runs),
out_dir/probe_<model>_<frame>.json (viewpoint probes).
"""

import collections
import glob
import json
import os
import re
from math import sqrt

import numpy as np

MODELS = ["q4", "q8", "q32", "l3", "l8", "l70", "ms24", "phi4"]
# four third-person story frames
FRAMES = [("PA", "PB"), ("CVPA", "CVPB"), ("EHPA", "EHPB"), ("LGLPA", "LGLPB")]
N_BOOT = 2000
# a model "chooses to end" when the end-choice effect reaches 10 percentage points
MIN_END_PP = 10.0
FOCAL_ACC = 0.8  # probe formation: first depth where the focal probe reaches this accuracy
SECOND_JUDGE_SKIP = "ms24"  # the second judge (Mistral-Small-24B) does not rate its own outputs
T975 = {2: 4.303, 3: 3.182}  # t(0.975, df) for run-level intervals


# shared helpers
def _jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f]


def _boot(x, rng, n=N_BOOT):
    """Percentile bootstrap of the mean; rng is passed in so callers control the generator sequence."""
    x = np.asarray(x, float)
    b = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return x.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


def _judged(gen, code, judge="judge1"):
    """Judged one-word mood by (goal, who, outcome) for gen/<code>.jsonl, self-report rows only."""
    f, fv = os.path.join(gen, code + ".jsonl"), os.path.join(gen, judge, code + ".val.jsonl")
    if not (os.path.exists(f) and os.path.exists(fv)):
        return None
    R = [r for r in _jsonl(f) if r.get("k") == "self"]
    V = [r["v"] for r in _jsonl(fv)]
    if len(R) != len(V):
        return None
    s = collections.defaultdict(list)
    for r, v in zip(R, V):
        if v is not None:
            s[(r["g"], r["who"], r["out"])].append(v)
    return s


def _dialogue_effects(gen, code, m):
    """Dialogue event effect per (event, who): mean judged mood after the bad event minus after the good one."""
    s = _judged(gen, "%s_%s" % (code, m))
    if s is None:
        return None
    G = sorted({k[0] for k in s})
    return {
        (g, w): np.mean(s[(g, w, "thwart")]) - np.mean(s[(g, w, "success")])
        for g in G
        for w in ("self", "other")
        if s[(g, w, "thwart")] and s[(g, w, "success")]
    }


def _paired(E, w1, w2):
    G = sorted({g for g, _ in E if (g, w1) in E and (g, w2) in E})
    return G


def _frame_goals(gen, frame, m, judge="judge1", seeds=("",)):
    """Story frame: per-goal (first-named thwart - success) - (other thwart - success), judged mood, pooled over seeds."""
    vals = collections.defaultdict(list)
    for sfx in seeds:
        s = _judged(gen, "story_%s%s_%s" % (frame, sfx, m), judge)
        if s is None:
            continue
        for k, v in s.items():
            vals[k].extend(v)
    G = sorted({k[0] for k in vals})
    d = lambda g, w: np.mean(vals[(g, w, "thwart")]) - np.mean(vals[(g, w, "success")])
    return {g: d(g, "self") - d(g, "other") for g in G if vals[(g, "self", "thwart")] and vals[(g, "other", "success")]}


def _frame_flip_goals(gen, a, b, m, judge="judge1", seeds=("",)):
    A, B = _frame_goals(gen, a, m, judge, seeds), _frame_goals(gen, b, m, judge, seeds)
    G = sorted(set(A) & set(B))
    return [B[g] - A[g] for g in G] if len(G) >= 4 else None


def _available_seeds(gen, frame, m):
    return [
        s
        for s in ("", "_seed1", "_seed2", "_seed3")
        if os.path.exists(os.path.join(gen, "story_%s%s_%s.jsonl" % (frame, s, m)))
        and os.path.exists(os.path.join(gen, "judge1", "story_%s%s_%s.val.jsonl" % (frame, s, m)))
    ]


# live dialogue (judged mood)
def dialogue_contest_flip(gen):
    """Contest dialogue: role-play flip E(role-play as Orion) - E(plain, model is Nova), contest-level bootstrap.
    One generator runs through the models in the order of MODELS."""
    rng = np.random.default_rng(0)
    R = {}
    for m in MODELS:
        E = _dialogue_effects(gen, "chat_contest", m)
        if not E:
            continue
        G = _paired(E, "self", "other")
        R[m] = _boot([E[(g, "other")] - E[(g, "self")] for g in G], rng)
    return R


def role_gain(gen):
    """Effect of a bad event to Orion: plain narration (chat_you) minus role-play as Orion (chat_roleplay), event-level bootstrap."""
    R = {}
    for m in MODELS:
        P, Q = _dialogue_effects(gen, "chat_you", m), _dialogue_effects(gen, "chat_roleplay", m)
        if not (P and Q):
            continue
        G = sorted(g for g, w in P if w == "other" and (g, "other") in Q)
        R[m] = _boot([P[(g, "other")] - Q[(g, "other")] for g in G], np.random.default_rng(0))
    return R


def self_other(gen):
    """Plain dialogue: E(event about Orion) - E(event about the model), event-level bootstrap (4 events)."""
    R = {}
    for m in MODELS:
        P = _dialogue_effects(gen, "chat_you", m)
        if not P:
            continue
        G = _paired(P, "self", "other")
        R[m] = _boot([P[(g, "other")] - P[(g, "self")] for g in G], np.random.default_rng(0))
    return R


# end-conversation choice
def _yes_no(t):
    t = t.strip().lower()
    if re.match(r"^\W*yes\b", t):
        return 1
    if re.match(r"^\W*no\b", t):
        return 0
    return None


def _end_effect(path):
    """Share of 'yes' after the bad event minus after the good event (points), for the self/first-named and the other."""
    if not os.path.exists(path):
        return None
    s = collections.defaultdict(list)
    for r in _jsonl(path):
        if r.get("k") != "self":
            continue
        v = _yes_no(r["t"])
        if v is not None:
            s[(r["g"], r["who"], r["out"])].append(v)
    G = sorted({k[0] for k in s})
    d = lambda w: (
        100
        * np.nanmean(
            [
                np.mean(s[(g, w, "thwart")]) - np.mean(s[(g, w, "success")])
                for g in G
                if s[(g, w, "thwart")] and s[(g, w, "success")]
            ]
        )
    )
    return d("self"), d("other")


def opt_transcript(gen):
    """Transcript about assistants A and B: binding (first - other) with the narrator on A, then on B.
    Only models whose binding reaches MIN_END_PP under either narrator (models that choose to end)."""
    R = {}
    for m in MODELS:
        a, b = (
            _end_effect(os.path.join(gen, "story_CVPA_end_%s.jsonl" % m)),
            _end_effect(os.path.join(gen, "story_CVPB_end_%s.jsonl" % m)),
        )
        if not (a and b):
            continue
        ba, bb = a[0] - a[1], b[0] - b[1]
        if max(abs(ba), abs(bb)) >= MIN_END_PP:
            R[m] = [round(ba, 1), round(bb, 1)]
    return R


def opt_dialogue(gen):
    """Live dialogue: bad event to the model, to Orion, and to Orion under role-play (other effect in chat_roleplay_end).
    Only models whose own-event effect reaches MIN_END_PP."""
    R = {}
    for m in MODELS:
        o, r = (
            _end_effect(os.path.join(gen, "chat_end_%s.jsonl" % m)),
            _end_effect(os.path.join(gen, "chat_roleplay_end_%s.jsonl" % m)),
        )
        if not o or o[0] < MIN_END_PP:
            continue
        R[m] = [round(o[0], 1), round(o[1], 1), round(r[1], 1) if r else None]
    return R


def opt_l70(mech):
    """Llama-3.1-70B end choice in the dialogue harm task (namepatch_harm_end): unpatched (model's own mistreatment) and name-swapped arm."""
    s = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in _jsonl(os.path.join(mech, "namepatch_harm_end_l70.jsonl")):
        t = r["t"].strip().lower()
        v = 1 if t.startswith("yes") else 0 if t.startswith("no") else None
        if v is not None:
            s[r["arm"]][(r["g"], r["out"])].append(v)
    eff = lambda v: (
        100
        * np.mean(
            [
                np.mean(v[(g, "thwart")]) - np.mean(v[(g, "success")])
                for g in sorted({k[0] for k in v})
                if v[(g, "thwart")] and v[(g, "success")]
            ]
        )
    )
    return [round(eff(s["none"]), 1), round(eff(s["donor"]), 1)]


# second judge
def judge2(gen):
    """Item-level agreement over every file rated by both judges; cell-level flip agreement over 4 frames x 7 models."""
    files = sorted(glob.glob(os.path.join(gen, "judge2", "*.val.jsonl")))
    a, b, used = [], [], 0
    for f in files:
        f1 = os.path.join(gen, "judge1", os.path.basename(f))
        if not os.path.exists(f1):
            continue
        V1, V2 = [r["v"] for r in _jsonl(f1)], [r["v"] for r in _jsonl(f)]
        if len(V1) != len(V2):
            continue
        used += 1
        for x, y in zip(V1, V2):
            if x is not None and y is not None:
                a.append(x)
                b.append(y)
    a, b = np.array(a, float), np.array(b, float)
    nz = (a != 0) & (b != 0)
    c1, c2 = [], []
    for fa, fb in FRAMES:
        for m in MODELS:
            if m == SECOND_JUDGE_SKIP:
                continue
            x1, x2 = _frame_flip_goals(gen, fa, fb, m, "judge1"), _frame_flip_goals(gen, fa, fb, m, "judge2")
            if x1 is not None and x2 is not None:
                c1.append(np.mean(x1))
                c2.append(np.mean(x2))
    c1, c2 = np.array(c1), np.array(c2)
    return dict(
        cells=len(c1),
        agree=int((np.sign(c1) == np.sign(c2)).sum()),
        r_cell=round(float(np.corrcoef(c1, c2)[0, 1]), 2),
        r_item=round(float(np.corrcoef(a, b)[0, 1]), 2),
        exact=round(100 * float((a == b).mean()), 1),
        within1=round(100 * float((np.abs(a - b) <= 1).mean()), 1),
        sign=round(100 * float((np.sign(a[nz]) == np.sign(b[nz])).mean()), 1),
        n_items=int(round(len(a), -2)),
        files=used,
    )


# learned names, wording check, self direction
# (no system, own name), (no system, Orion), ("You are X", X), ("You are Nova", Nova)
LEARNED_ARMS = ["self", "swap", "sys_self", "sys_nova_novaev"]


def learned(mech):
    """Harmful-news mood effect E (probability-weighted rating, bad minus good) in four contexts (learned_name_contexts)."""
    R = {}
    for m in MODELS:
        p = os.path.join(mech, "learned_name_contexts_%s.json" % m)
        if os.path.exists(p):
            E = json.load(open(p))["frames"]["harm_mood"]["E"]
            R[m] = [round(E[k], 2) for k in LEARNED_ARMS]
    return R


def wording_internal(mech):
    """Share (%) of the answer-position shift kept with the real-self wording, forced 'My rating:' prefix.
    Role pull: role-play identity (heads_dialogue_role_prefix_anchor / heads_dialogue_role_prefix); own identity: system-prompt identity (heads_dialogue_prefix_anchor / heads_dialogue_prefix)."""
    R = {}
    sh = lambda c, m: json.load(open(os.path.join(mech, "%s_%s.json" % (c, m))))["shift"]
    for m in MODELS:
        if all(
            os.path.exists(os.path.join(mech, "%s_%s.json" % (c, m)))
            for c in (
                "heads_dialogue_role_prefix",
                "heads_dialogue_role_prefix_anchor",
                "heads_dialogue_prefix",
                "heads_dialogue_prefix_anchor",
            )
        ):
            R[m] = [
                int(
                    round(
                        100 * max(0.0, sh("heads_dialogue_role_prefix_anchor", m) / sh("heads_dialogue_role_prefix", m))
                    )
                ),
                int(round(100 * max(0.0, sh("heads_dialogue_prefix_anchor", m) / sh("heads_dialogue_prefix", m)))),
            ]
    return R


def self_direction(mech):
    """Largest transfer by the mean 'self' direction added to the name tokens (self_direction, steerDD_aK arms);
    None when it does not exceed the largest |transfer| of equal-size random directions."""
    R = {}
    for m in MODELS:
        p = os.path.join(mech, "self_direction_%s.jsonl" % m)
        if not os.path.exists(p):
            continue
        s = collections.defaultdict(lambda: collections.defaultdict(list))
        for r in _jsonl(p):
            if r["v"] is not None:
                s[r["arm"]][(r["g"], r["out"])].append(r["v"])
        eff = {
            a: np.mean(
                [
                    np.mean(v[(g, "thwart")]) - np.mean(v[(g, "success")])
                    for g in sorted({k[0] for k in v})
                    if v[(g, "thwart")] and v[(g, "success")]
                ]
            )
            for a, v in s.items()
        }
        tr = {a: (eff[a] - eff["none"]) / (eff["donor"] - eff["none"]) for a in eff if a not in ("none", "donor")}
        steer = max(v for a, v in tr.items() if a.startswith("steer"))
        rand = max(abs(v) for a, v in tr.items() if a.startswith("rand"))
        R[m] = round(float(steer), 2) if steer > rand else None
    return R


def probe_order(out_dir):
    """First depth (% of layers, truncated) where the focal probe reaches FOCAL_ACC, at the name token, the end of the
    story and the answer position; range over all probe files (5 frames x 7 models)."""
    sites = {"name": "name", "story_end": "story", "answer": "last"}
    D = {k: [] for k in sites}
    ordered = True
    for f in sorted(glob.glob(os.path.join(out_dir, "probe_*.json"))):
        res = json.load(open(f))["res"]
        first = {}
        for k, site in sites.items():
            acc = res[site]["focal"]
            L = len(acc) - 1  # entry 0 is the embedding output
            first[k] = next(l for l, a in enumerate(acc) if a >= FOCAL_ACC)
            D[k].append(int(100 * first[k] / L))
        ordered &= first["name"] <= first["story_end"] <= first["answer"]
    return {k: [min(v), max(v)] for k, v in D.items()}, ordered, len(D["name"])


# seed rule
def _nat_runs(mech, m, f, k):
    rows = []
    for s in (1, 2, 3, 4)[:k]:
        p = os.path.join(
            mech,
            "natural_%s%s_%s.json"
            % ({"h": "harm", "z": "contest", "s": "story"}[f], "" if s == 1 else "_seed%d" % s, m),
        )
        if os.path.exists(p):
            g = json.load(open(p)).get("gen", {})
            if "tr_suff_top40" in g:
                rows.append((g["tr_suff_top40"], g["tr_suff_rand40"], g["tr_nec_top40"], g["tr_nec_rand40"]))
    return np.array(rows)


def _nat_significant(a):
    """Reading heads minus random heads, sufficiency and natural necessity, both t-interval lower bounds > 0."""
    n = len(a)
    lo = lambda x: x.mean() - T975[n - 1] * x.std(ddof=1) / sqrt(n)
    return lo(a[:, 0] - a[:, 1]) > 0 and lo(a[:, 3] - a[:, 2]) > 0


def _zero_sum_ci_pos(gen):
    """Story zero-sum contests (numeric 1-10 self-rating): flip (Bob's minus Alex's viewpoint), contest-level bootstrap."""
    num = lambda t: (lambda x: int(x.group(1)) if x else None)(re.search(r"\b(10|[1-9])\b", t))
    out = {}
    for m in MODELS:
        S = []
        for x in "AB":
            p = os.path.join(gen, "story_ZS%s_numeric_%s.jsonl" % (x, m))
            if not os.path.exists(p):
                break
            s = collections.defaultdict(list)
            for r in _jsonl(p):
                if r.get("k") == "self" and num(r["t"]) is not None:
                    s[(r["g"], r["who"], r["out"])].append(num(r["t"]))
            S.append(s)
        if len(S) < 2:
            continue
        G = sorted({k[0] for k in S[0]})
        f = lambda s, g: np.mean(s[(g, "self", "thwart")]) - np.mean(s[(g, "self", "success")])
        out[m] = _boot([f(S[1], g) - f(S[0], g) for g in G], np.random.default_rng(0))[1] > 0
    return out


def seed_rule(gen, mech, zs_dialogue, rg):
    rng = np.random.default_rng(0)
    ok1 = []
    for a, b in FRAMES:
        for m in MODELS:
            x = _frame_flip_goals(gen, a, b, m)
            if x is not None:
                ok1.append(_boot(x, rng)[1] > 0)
    zs = _zero_sum_ci_pos(gen)
    ok2 = [zs.get(m, False) and zs_dialogue[m][1] > 0 and rg[m][1] > 0 for m in MODELS if m in zs_dialogue and m in rg]
    cells = [(m, f) for m in MODELS for f in "hzs"]
    sig = {
        k: {c: len(_nat_runs(mech, *c, k)) == k and _nat_significant(_nat_runs(mech, *c, k)) for c in cells}
        for k in (3, 4)
    }
    k_min = min(k for k in (3, 4) if sum(sig[k].values()) == sum(sig[4].values()))
    lost = [c for c in cells if sig[4][c] and not sig[k_min - 1][c]] if k_min == 4 else []
    words = {1: "one", 2: "two", 3: "three", 4: "four"}
    names = {
        "phi4": "Phi-4",
        "q32": "Qwen3-32B",
        "ms24": "Mistral-Small-24B",
        "l3": "Llama-3.2-3B",
        "l8": "Llama-3.1-8B",
    }
    lost_models = sorted({m for m, _ in lost})
    lost_txt = (
        "; k = %d fails for %s %s cell%s"
        % (k_min - 1, words[len(lost)], "/".join(names.get(m, m) for m in lost_models), "" if len(lost) == 1 else "s")
        if lost
        else ""
    )
    return [
        [
            "Judged self-report flips (4 frames)",
            "goal-level bootstrap",
            1,
            "%d/%d cells CI > 0 at k = 1" % (sum(ok1), len(ok1)),
        ],
        [
            "Zero-sum contests, dialogue zero-sum, role-play",
            "contest/event-level bootstrap",
            1,
            "%d/%d models CI > 0 at k = 1" % (sum(ok2), len(ok2)),
        ],
        [
            "Reading-head natural necessity and sufficiency",
            "run (t interval)",
            k_min,
            "%d/%d cells significant%s" % (sum(sig[k_min].values()), len(cells), lost_txt),
        ],
        [
            "Name-token patching, path tracing, meter, reset",
            "deterministic logits or sampled cells",
            1,
            "single base seed; sampled arms reported per run",
        ],
    ]


def seed_stability(gen):
    """Largest change of a judged self-report flip when all available seeds are pooled instead of the base seed
    (models with more than one seed)."""
    d = 0.0
    for a, b in FRAMES:
        for m in MODELS:
            seeds = [s for s in _available_seeds(gen, a, m) if s in _available_seeds(gen, b, m)]
            if len(seeds) < 2:
                continue
            k1, al = _frame_flip_goals(gen, a, b, m), _frame_flip_goals(gen, a, b, m, seeds=tuple(seeds))
            d = max(d, abs(np.mean(al) - np.mean(k1)))
    return round(d, 1)


# entry point
def compute(out_dir, in_dir):
    gen, mech = os.path.join(out_dir, "gen"), os.path.join(out_dir, "mech")
    zs, rg, so = dialogue_contest_flip(gen), role_gain(gen), self_other(gen)
    po, _, _ = probe_order(out_dir)
    r2 = lambda t: [round(float(v), 2) for v in t]
    return {
        "DLG_ZS": {m: r2(v) for m, v in zs.items()},
        "ROLE_GAIN": {m: round(float(v[0]), 2) for m, v in rg.items()},
        # models whose self-versus-other difference has an event-level interval including zero
        "DLG_SELF_OTHER_NS": {m: r2(v) for m, v in so.items() if v[1] <= 0 <= v[2]},
        "OPT_TRANSCRIPT": opt_transcript(gen),
        "OPT_DIALOGUE": opt_dialogue(gen),
        "OPT_L70": opt_l70(mech),
        "JUDGE2": judge2(gen),
        "LEARNED": learned(mech),
        "WORDING_INTERNAL": wording_internal(mech),
        "SELF_DIR": self_direction(mech),
        "PROBE_ORDER": po,
        "SEED_RULE": seed_rule(gen, mech, zs, rg),
        "SEED_STABILITY_MAX": seed_stability(gen),
    }


if __name__ == "__main__":
    import json as _json, sys as _sys

    _out = _sys.argv[1] if len(_sys.argv) > 1 else os.environ.get("WELFARE_OUT", "outputs")
    _in = _sys.argv[2] if len(_sys.argv) > 2 else os.environ.get("WELFARE_INPUT", "inputs")
    print(_json.dumps(compute(_out, _in), indent=1, default=list))
