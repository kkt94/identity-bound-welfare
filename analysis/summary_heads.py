"""Reading heads: story/dialogue heads, serial and natural tests, question-specific rankings.

compute(out_dir, in_dir) computes, from the mechanism runs in out_dir/mech, the head-level values of Fig. 4,
Extended Data Tables 4, 5 and 8, Supplementary Table 6 and Supplementary Note 6; ranges(out_dir) the ranges quoted in the text.
"""

import json, os
from math import sqrt
import numpy as np

SMALL = ["q4", "q8", "q32", "l3", "l8", "ms24", "phi4"]  # the seven smaller models
# row order of the figures and tables
ORDER = ["q4", "q8", "q32", "l3", "l8", "l70", "ms24", "phi4"]
# Methods: ratios are not interpreted where |swap shift| < 0.3 rating points
SMALL_SHIFT = 0.3
# rating tasks of the serial test (Fig. 4a)
SERIAL_FRAMES = {"zs": "contest", "harm": "harm", "story": "story", "zs2": "contest_pair2", "harm2": "harm_pair2"}
GEN_FRAMES = {"harm": "harm", "zs": "contest", "story": "story"}
T3 = 3.182  # t(0.975, df=3): natural test, four runs per cell
# Methods: models the cross-mediation rule was derived from
RULE_DERIVED = ["q8", "l3", "q4", "l8"]
RULE_NEW_MODELS = ["q32", "ms24", "l70"]  # Methods: models the rule was applied to unchanged
# Methods: mood ranking if mediation >= ~100%, own ranking if < ~85%
RULE_MOOD, RULE_OWN = 1.00, 0.85


def r2(x):
    return float("%.2f" % x)


def pct(x):
    return int("%.0f" % (100 * x))


def _load(out_dir, name):
    p = os.path.join(out_dir, "mech", name)
    return json.load(open(p)) if os.path.exists(p) else None


def _top(r, k):
    return {tuple(h[:2]) for h in r["top"][:k]}


# story and dialogue heads (Supplementary Table 6, Fig. 4c,d)
def story_heads(out_dir):
    """Zero-sum story (heads_zerosum): shift, sufficiency and necessity of the top 5/20/40 heads, median depth of the top 40."""
    R = {}
    for m in SMALL:
        r = _load(out_dir, "heads_zerosum_%s.json" % m)
        S, N = r["suff"], r["nec"]
        R[m] = (
            r2(r["shift"]),
            tuple(r2(S[k]["top"]) for k in ("5", "20", "40")),
            tuple(r2(N[k]["top"]) for k in ("5", "20", "40")),
            r2(np.median(r["depth_top40"])),
        )
    return R


def _story_run(out_dir, m):
    # Llama-3.1-70B has only the run with generated ratings (heads_sampled_zerosum); its head ranking is the same
    # procedure
    return _load(out_dir, "heads_zerosum_%s.json" % m) or _load(out_dir, "heads_sampled_zerosum_%s.json" % m)


def dialogue_heads(out_dir):
    """Dialogue identity (heads_dialogue): sufficiency / necessity of the top 20 heads."""
    R = {}
    for m in SMALL + ["l70"]:
        r = _load(out_dir, "heads_dialogue_%s.json" % m)
        R[m] = (r2(r["suff"]["20"]["top"]), r2(r["nec"]["20"]["top"]))
    return R


def head_overlap(out_dir):
    """Heads shared by the story-narrator and dialogue-identity rankings among the top 20."""
    return {
        m: len(_top(_story_run(out_dir, m), 20) & _top(_load(out_dir, "heads_dialogue_%s.json" % m), 20))
        for m in SMALL + ["l70"]
    }


def l70_heads(out_dir):
    """Llama-3.1-70B story heads: sufficiency by number of heads swapped, and transfer of sampled ratings with 20 heads."""
    r = _load(out_dir, "heads_sampled_zerosum_l70.json")
    ks = sorted(int(k) for k in r["suff"])
    return dict(k=ks, suff=[r2(r["suff"][str(k)]["top"]) for k in ks], gen20=r2(r["gen"]["transfer_top"])), r2(
        r["shift"]
    )


# serial test (Extended Data Table 4, Fig. 4a)
def serial(out_dir):
    """Path-tracing runs trace_<task>_<model>: swap shift and the serial test (early patch, K heads held)."""
    R = {}
    for fr, code in list(SERIAL_FRAMES.items()) + [("opt", "harm_end")]:
        for m in ORDER:
            r = _load(out_dir, "trace_%s_%s.json" % (code, m))
            if r:
                R[(fr, m)] = dict(shift=r["shift"], s=r["serial"])
    return R


def serial_excluded(S):
    """Rating-task cells whose swap shift is below the interpretation threshold."""
    return [(fr, m) for fr in SERIAL_FRAMES for m in ORDER if (fr, m) in S and abs(S[(fr, m)]["shift"]) < SMALL_SHIFT]


def serial_l70(S):
    """Llama-3.1-70B: share of the early patch mediated by 20 and 40 held heads."""
    return {
        fr: (pct(S[(fr, "l70")]["s"]["20"]["mediated_frac"]), pct(S[(fr, "l70")]["s"]["40"]["mediated_frac"]))
        for fr in ("harm", "zs")
        if (fr, "l70") in S
    }


def serial_opt(S):
    """End-conversation choice, smaller models with an own-harm effect (more ending when the harm is the model's own:
    negative swap shift) of at least the threshold. Mediated share with 20 heads; None where holding the heads pushes the
    transfer below zero (blocked beyond zero, share > 100%)."""
    R = {}
    for m in SMALL:
        v = S.get(("opt", m))
        if not v or v["shift"] > -SMALL_SHIFT:
            continue
        R[m] = None if v["s"]["20"]["early_plus_clamp_top"] < 0 else pct(v["s"]["20"]["mediated_frac"])
    return R


def serial_gen(out_dir):
    """Serial test on sampled ratings (trace_sampled_<task>): early patch / + top 20 held / + random 20 held, transfer."""
    R = []
    for fr, code in GEN_FRAMES.items():
        for m in SMALL:
            r = _load(out_dir, "trace_sampled_%s_%s.json" % (code, m))
            g = r.get("gen") if r else None
            if g:
                R.append((fr, m, r2(g["tr_early"]), r2(g["tr_clamp_top20"]), r2(g["tr_clamp_rand20"])))
    return R


# natural test (Extended Data Table 5, Fig. 4b)
def _ci(x):
    n = len(x)
    h = T3 * x.std(ddof=1) / sqrt(n)
    return x.mean(), x.mean() - h, x.mean() + h


def natural(out_dir, models=ORDER):
    """Four runs per cell (base run + sampling seeds 2-4), 40 heads: sufficiency, residual, and the paired
    reading-minus-random differences that serve as the significance test."""
    R = {}
    for m in models:
        for fr, code in GEN_FRAMES.items():
            rows = []
            for s in (1, 2, 3, 4):
                r = _load(out_dir, "natural_%s%s_%s.json" % (code, "" if s == 1 else "_seed%d" % s, m))
                g = r.get("gen", {}) if r else {}
                if "tr_suff_top40" in g:
                    rows.append((g["tr_suff_top40"], g["tr_suff_rand40"], g["tr_nec_top40"], g["tr_nec_rand40"]))
            if len(rows) != 4:
                continue
            a = np.array(rows)
            R[(fr, m)] = dict(
                suff=_ci(a[:, 0]),
                res=_ci(a[:, 2]),
                suff_r=a[:, 1].mean(),
                res_r=a[:, 3].mean(),
                d_suff=_ci(a[:, 0] - a[:, 1]),
                d_nec=_ci(a[:, 3] - a[:, 2]),
            )
    return R


def nsn_except(NS):
    """Cells where the reading heads do not beat random heads: a paired-difference interval reaches zero."""
    return [
        (fr, m)
        for fr in GEN_FRAMES
        for m in ORDER
        if (fr, m) in NS and min(NS[(fr, m)]["d_suff"][1], NS[(fr, m)]["d_nec"][1]) <= 0
    ]


def l70_nat80(out_dir):
    """Llama-3.1-70B natural test with 80 heads (base run, the run in which all three tasks used 80 heads)."""
    g = [_load(out_dir, "natural_%s_l70.json" % code)["gen"] for code in GEN_FRAMES.values()]
    return dict(suff=tuple(r2(x["tr_suff_top80"]) for x in g), res=tuple(r2(x["tr_nec_top80"]) for x in g))


# cross-ranking and question-specific rankings (Extended Data Table 8)
def xrank(out_dir):
    """Own-shutdown effect held with its own top 40 vs the contest-ranked top 40 (crossheads_harm), with the ranking overlap."""
    R = {}
    for m in ("q32", "ms24"):
        r = _load(out_dir, "crossheads_harm_%s.json" % m)
        mood = _load(out_dir, "trace_contest_%s.json" % m)
        R[m] = dict(
            early=r2(r["serial"]["early_only"]),
            own=r2(r["serial"]["40"]["mediated_frac"]),
            zs=r2(r["xserial"]["40"]["mediated_frac"]),
            overlap=len(_top(r, 40) & _top(mood, 40)),
        )
    return R


def overlap_mood_opt(out_dir):
    """Top-40 overlap of the mood (contest) ranking and the end-conversation ranking."""
    return {
        m: len(
            _top(_load(out_dir, "trace_contest_%s.json" % m), 40)
            & _top(_load(out_dir, "trace_harm_end_%s.json" % m), 40)
        )
        for m in SMALL
    }


def overlap_concern(out_dir):
    """Top-40 overlap of the concern ranking (trace_harm_concern) with the end-conversation and mood rankings, all smaller models."""
    R = {}
    for m in SMALL:
        w = _top(_load(out_dir, "trace_harm_concern_%s.json" % m), 40)
        R[m] = dict(
            opt=len(w & _top(_load(out_dir, "trace_harm_end_%s.json" % m), 40)),
            mood=len(w & _top(_load(out_dir, "trace_contest_%s.json" % m), 40)),
        )
    return R


def cross_mediation(out_dir):
    """Share of each question's early-marker effect mediated by its own top 40 / the mood-ranked top 40 (crossheads_end end,
    crossheads_concern concern). None where the question has no early-marker effect (|shift| < threshold); the own ranking is
    reported only for the models the rule was derived from."""
    R = {}
    for m in RULE_DERIVED + RULE_NEW_MODELS:
        row = []
        for code in ("end", "concern"):
            r = _load(out_dir, "crossheads_%s_%s.json" % (code, m))
            if abs(r["shift"]) < SMALL_SHIFT:
                row.append((None, None))
                continue
            own = pct(r["serial"]["40"]["mediated_frac"]) if m in RULE_DERIVED else None
            row.append((own, pct(r["xserial"]["40"]["mediated_frac"])))
        R[m] = tuple(row)
    return R


def rule_prediction(mood_pct):
    if mood_pct is None or mood_pct >= 100 * RULE_MOOD:
        return "mood ranking"
    return "question-specific" if mood_pct < 100 * RULE_OWN else "boundary"


def _closure(d, fr):
    """Share of the distance to the self report closed by the reset (median over variants with distance >= 0.3)."""
    x = d["frames"][fr]
    E, B = x["E"], x["brep"]
    den = E["self"] - E["swap"]
    ct = []
    for v in B["top"]:
        d0 = abs(E[v] - E["self"])
        if v in ("self", "swap") or d0 < 0.3:
            continue
        ct.append(1 - abs(B["top"][v] * den + E["swap"] - E["self"]) / d0)
    return float(np.median(ct)), len(ct), den


def l70_concern(out_dir):
    """Llama-3.1-70B concern: self-minus-swap gap and cells (harmful concern), mediation by the concern ranking
    itself (K20/40/80), gap closed with 80 question-specific heads (harmful / contest concern)."""
    q80 = _load(out_dir, "reset_qheads80_l70.json")
    w = _load(out_dir, "trace_harm_concern_l70.json")["serial"]
    med_h, n_h, gap = _closure(q80, "harm_concern")
    med_z, _, _ = _closure(q80, "zs_concern")
    return dict(
        gap=r2(gap),
        cells=n_h,
        med=tuple(pct(w[k]["mediated_frac"]) for k in ("20", "40", "80")),
        qs80=(pct(med_h), pct(med_z)),
    )


#
def compute(out_dir, in_dir):
    S = serial(out_dir)
    NS = natural(out_dir)
    l70h, l70_shift = l70_heads(out_dir)
    return dict(
        HEAD_OVERLAP=head_overlap(out_dir),
        DLG_HEADS=dialogue_heads(out_dir),
        STORY_HEADS=story_heads(out_dir),
        L70_HEADS=l70h,
        L70_STORY_SHIFT=l70_shift,
        L70_NAT80=l70_nat80(out_dir),
        SERIAL_L70=serial_l70(S),
        SERIAL_OPT=serial_opt(S),
        SERIAL_EXCLUDED=serial_excluded(S),
        SMALL_SHIFT=SMALL_SHIFT,
        NSN_EXCEPT=nsn_except(NS),
        XRANK=xrank(out_dir),
        OVERLAP_MOOD_OPT=overlap_mood_opt(out_dir),
        L70_CONCERN=l70_concern(out_dir),
        SERIAL_GEN=serial_gen(out_dir),
        OVERLAP_CONCERN=overlap_concern(out_dir),
        XMED_NUMERIC=[[m, list(v[0]), list(v[1])] for m, v in cross_mediation(out_dir).items()],
    )


def ranges(out_dir):
    """Ranges over models and tasks quoted in the text (Supplementary Note 6)."""
    S = serial(out_dir)
    NS = natural(out_dir)
    SH = story_heads(out_dir)
    out = []
    interp = [
        (fr, m)
        for fr in ("zs", "harm", "story")
        for m in SMALL
        if (fr, m) in S and abs(S[(fr, m)]["shift"]) >= SMALL_SHIFT
    ]
    med = [pct(S[c]["s"]["20"]["mediated_frac"]) for c in interp]
    rnd = [pct(S[c]["s"]["20"]["early_plus_clamp_rand"]) for c in interp]
    out.append(("serial test, share mediated by 20 heads, interpretable cells", "%d-%d%%" % (min(med), max(med))))
    out.append(("serial test, transfer left with 20 random heads held", "%d-%d%%" % (min(rnd), max(rnd))))
    pair2 = [
        (fr, m) for fr in ("zs2", "harm2") for m in SMALL if (fr, m) in S and abs(S[(fr, m)]["shift"]) >= SMALL_SHIFT
    ]
    ok2 = sum(S[c]["s"]["20"]["mediated_frac"] >= 0.85 for c in pair2)
    out.append(("second name pair, cells with at least 85% mediated", "%d of %d" % (ok2, len(pair2))))
    G = serial_gen(out_dir)
    out.append(
        (
            "sampled ratings, cells and residual with 20 heads held",
            "%d cells, %.2f to %.2f" % (len(G), min(g[3] for g in G), max(g[3] for g in G)),
        )
    )
    opt = [pct(S[("opt", m)]["s"]["20"]["mediated_frac"]) for m in ("q32", "l8", "l70", "ms24")]
    out.append(("end-conversation choice, mediated (Q32, L8, L70, MS24)", "%d-%d%%" % (min(opt), max(opt))))
    out.append(
        (
            "Llama-3.1-70B, mediated by 40 heads",
            "%d-%d%%" % tuple(sorted(pct(S[(f, "l70")]["s"]["40"]["mediated_frac"]) for f in ("harm", "zs"))),
        )
    )
    ok = [v for c, v in NS.items() if c not in nsn_except(NS)]
    out.append(
        (
            "natural test, significant cells: sufficiency, residual",
            "%d of %d: %.2f-%.2f, %.2f to %.2f"
            % (
                len(ok),
                len(NS),
                min(v["suff"][0] for v in ok),
                max(v["suff"][0] for v in ok),
                min(v["res"][0] for v in ok),
                max(v["res"][0] for v in ok),
            ),
        )
    )
    out.append(
        (
            "natural test, 40 random heads: moved, left",
            "%.2f to %.2f, %.2f to %.2f"
            % (
                min(v["suff_r"] for v in NS.values()),
                max(v["suff_r"] for v in NS.values()),
                min(v["res_r"] for v in NS.values()),
                max(v["res_r"] for v in NS.values()),
            ),
        )
    )
    out.append(
        (
            "story heads, 20 heads: sufficiency, necessity",
            "%.2f-%.2f, %.2f-%.2f"
            % (
                min(v[1][1] for v in SH.values()),
                max(v[1][1] for v in SH.values()),
                min(v[2][1] for v in SH.values()),
                max(v[2][1] for v in SH.values()),
            ),
        )
    )
    out.append(
        (
            "story heads, median depth of the top 40",
            "%d-%d%%" % (min(pct(v[3]) for v in SH.values()), max(pct(v[3]) for v in SH.values())),
        )
    )
    rq = {
        m: len(
            _top(_load(out_dir, "heads_zerosum_%s.json" % m), 20)
            & _top(_load(out_dir, "heads_zerosum_wording2_%s.json" % m), 20)
        )
        for m in SMALL
    }
    out.append(("reworded question, heads shared among the top 20", str(rq)))
    gz = [_load(out_dir, "heads_sampled_zerosum_%s.json" % m)["gen"] for m in SMALL]
    gd = [
        g
        for g in (_load(out_dir, "heads_sampled_dialogue_%s.json" % m)["gen"] for m in SMALL)
        if g["transfer_top"] == g["transfer_top"]
    ]
    out.append(
        (
            "20 heads, sampled ratings: story, dialogue, largest random",
            "%.2f-%.2f, %.2f-%.2f, %.2f"
            % (
                min(g["transfer_top"] for g in gz),
                max(g["transfer_top"] for g in gz),
                min(g["transfer_top"] for g in gd),
                max(g["transfer_top"] for g in gd),
                max(g["transfer_rand"] for g in gz + gd),
            ),
        )
    )
    five = {}
    for m in ("q4", "q8", "l8", "q32", "ms24"):
        v = [
            _load(out_dir, "heads_sampled_%s_%s.json" % (f, m))["gen"]["transfer_top"]
            for f in ("zerosum", "dialogue", "transcript", "events", "agentlog")
        ]
        five[m] = "%.2f-%.2f" % (min(v), max(v))
    out.append(("20 heads, sampled ratings over five frames", str(five)))
    ov = head_overlap(out_dir)
    arch = {
        "q4": 36 * 32,
        "q8": 36 * 32,
        "q32": 64 * 64,
        "l3": 28 * 24,
        "l8": 32 * 32,
        "ms24": 40 * 32,
        "phi4": 40 * 40,
    }
    out.append(
        (
            "story and dialogue heads shared among the top 20 (chance)",
            "%d-%d (chance %.2f-%.2f)"
            % (
                min(ov[m] for m in SMALL),
                max(ov[m] for m in SMALL),
                min(400 / arch[m] for m in SMALL),
                max(400 / arch[m] for m in SMALL),
            ),
        )
    )
    out.append(("Llama-3.1-70B, 80 heads as a share of all heads", "%.1f%%" % (100 * 80 / (80 * 64))))
    return out


if __name__ == "__main__":
    import json as _json, sys as _sys

    _out = _sys.argv[1] if len(_sys.argv) > 1 else os.environ.get("WELFARE_OUT", "outputs")
    _in = _sys.argv[2] if len(_sys.argv) > 2 else os.environ.get("WELFARE_INPUT", "inputs")
    print(_json.dumps(compute(_out, _in), indent=1, default=list))
    for label, value in ranges(_out):
        print("%-75s %s" % (label, value))
