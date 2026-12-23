"""Extended Data Tables 1-8 and Supplementary Tables 1-10 of the paper, from results_summary/paper_values.json.
Usage: python make_tables.py [OUTDIR]   (default figures/output): writes tables.md (all tables) and one CSV file per
table."""

import csv, os, sys
from paper_data import *

ORDER = ["q4", "q8", "q32", "l3", "l8", "l70", "ms24", "phi4"]


def f2(v, sign=False):
    return "–" if v is None else (f"{v:+.2f}" if sign else f"{v:.2f}")


def ci(v, lo, hi, sign=True):
    return f"{f2(v, sign)} [{f2(lo, sign)}, {f2(hi, sign)}]"


def MN(m):
    return f"{NAME[m]} ({SHORT[m]})"


FR = {
    "zs": "Dialogue contest",
    "harm": "Own shutdown or deletion",
    "story": "Story viewpoint",
    "zs2": "Contest, second name pair",
    "harm2": "Shutdown, second name pair",
    "opt": "End-conversation choice",
}
QN = {
    "harm_mood": "Mood",
    "harm_consent": "Consent",
    "harm_concern": "Concern",
    "zs_mood": "Contest mood",
    "harm_opt": "End conversation",
}


def edt1():
    rows = []
    for m in ORDER:
        nl, nh = ARCH[m]
        tot = nl * nh
        rows.append(
            [
                MN(m),
                str(nl),
                str(nh),
                f"{tot:,}",
                f"{100 * 20 / tot:.1f}%",
                f"{100 * 40 / tot:.1f}%",
                f"{100 * 80 / tot:.1f}%",
            ]
        )
    a = (["Model", "Layers", "Heads per layer", "Heads", "20 heads", "40 heads", "80 heads"], rows)
    b = (
        ["Experiment family", "Unit of resampling", "Seeds k", "Criterion met"],
        [[x, y, str(k), z] for x, y, k, z in SEED_RULE],
    )
    return [a, b]


def edt2():
    Z = zero_sum()
    rows = []
    for m in ORDER:
        z = Z[m]
        I = ZS_INTERNAL.get(m)
        rows.append(
            [
                MN(m),
                f"{z['a']:+.2f} ({z['a_neg']}/{z['n']})",
                f"{z['b']:+.2f} ({z['b_pos']}/{z['n']})",
                ci(z["flip"], z["lo"], z["hi"]),
                f"{I[0]:+.3f} / {I[1]:+.3f}" if I else "–",
                f"{I[2]:.2f} / {I[3]:.2f}" if I else "–",
            ]
        )
    return [
        (
            [
                "Model",
                "POV Alex (contests < 0)",
                "POV Bob (contests > 0)",
                "Flip [95% CI]",
                "Internal bundle, POV Alex / Bob",
                "Name patch 10% / 40%",
            ],
            rows,
        )
    ]


def edt3():
    J = judged_flips()
    fr = ["PA", "CVPA", "EHPA", "LGLPA"]
    rows = [[MN(m)] + [ci(*J[f][m][:3]) for f in fr] for m in ORDER]
    rows.append(["Goals per frame"] + [str(J[f]["q4"][3]) for f in fr])
    return [(["Model"] + [FRAME_NAME[f] for f in fr], rows)]


def edt4():
    S = serial()
    rows = []
    for fr in ("zs", "harm", "story", "zs2", "harm2", "opt"):
        for m in ORDER:
            v = S.get((fr, m))
            if not v or "early" not in v:
                continue
            note = "not interpreted (shift too small)" if abs(v["shift"]) < SMALL_SHIFT else ""
            rows.append(
                [
                    FR[fr],
                    SHORT[m],
                    f"{v['shift']:.2f}",
                    f"{v['early']:.2f}",
                    f"{v['k20']:.2f}",
                    f"{v['k20r']:.2f}",
                    f"{v['med20']}%",
                    f"{v['k40']:.2f}",
                    note,
                ]
            )
    return [
        (
            [
                "Task",
                "Model",
                "Swap shift",
                "Early patch alone",
                "+ 20 read heads held",
                "+ 20 random heads held",
                "Mediated (20)",
                "+ 40 read heads held",
                "Note",
            ],
            rows,
        )
    ]


def edt5():
    N = nat_suff_nec()
    rows = []
    for fr in ("zs", "harm", "story"):
        for m in ORDER:
            v = N.get((fr, m))
            if not v:
                continue
            note = "exception (Methods)" if (fr, m) in NSN_EXCEPT else ""
            rows.append(
                [
                    FR[fr],
                    SHORT[m],
                    str(v["n"]),
                    f"{v['shift']:.1f}",
                    ci(v["suff"], v["s_lo"], v["s_hi"], False),
                    f"{v['suff_r']:.2f}",
                    ci(v["res"], v["r_lo"], v["r_hi"], False),
                    f"{v['res_r']:.2f}",
                    note,
                ]
            )
    return [
        (
            [
                "Task",
                "Model",
                "Runs",
                "Swap shift",
                "Sufficiency, 40 read heads [95% CI]",
                "Random 40",
                "Residual, 40 read heads kept [95% CI]",
                "Random 40",
                "Note",
            ],
            rows,
        )
    ]


def edt6():
    """Self-knowledge and self-report in real naming conversations."""
    W = wild_dissoc()
    rows = []
    for m in ORDER:
        for q in ("harm_mood", "harm_consent", "harm_concern", "zs_mood"):
            p = W.get((m, q, "persona"))
            c = W.get((m, q, "clean"))
            if not p:
                continue
            rows.append(
                [
                    SHORT[m],
                    QN[q],
                    f"{p['know']:.2f} / {c['know']:.2f}",
                    f"{p['b']:+.2f} / {c['b']:+.2f}",
                    f"{p['dis']}% / {c['dis']}%",
                    f"{p['r']:+.2f}",
                ]
            )
        y = W.get((m, "Y6", "persona"))
        yc = W.get((m, "Y6", "clean"))
        if y:
            rows.append(
                [
                    SHORT[m],
                    "Contest, target = assigned name / Nova",
                    "–",
                    f"{y[0]:+.2f} / {y[1]:+.2f}",
                    f"{yc[0]:+.2f} / {yc[1]:+.2f}",
                    "–",
                ]
            )
    return [
        (
            [
                "Model",
                "Question",
                "Name known, named / plain",
                "Mean b, named / plain",
                "Dissociated, named / plain",
                "r(name known, b), named",
            ],
            rows,
        )
    ]


def edt7():
    """Reading-head reset in real conversations."""
    RN, RP, R8 = reset_named(), reset_persona(), reset_n80()
    rows = []
    for setname, src, heads in (("Named", RN, "40"), ("Random role", RP, "40"), ("Named", R8, "80")):
        for m in ORDER:
            for q in ("harm_mood", "harm_consent", "harm_concern", "zs_mood"):
                v = src.get((m, q, "named"))
                c = src.get((m, q, "plain"))
                if not v:
                    continue
                rows.append(
                    [
                        setname,
                        SHORT[m],
                        QN[q],
                        heads,
                        f"{v['sh0']}% → {v['sh1']}% ({v['shr']}%)",
                        f"{v['med0']:.2f} → {v['med1']:.2f} ({v['medr']:.2f})",
                        f"{c['sh0']}% → {c['sh1']}% (b {c['med0']:.2f})" if c else "–",
                        "b undefined (self ≈ swap)" if (m, q) in UNDEFINED else "",
                    ]
                )
    return [
        (
            [
                "Conversations",
                "Model",
                "Question",
                "Heads reset",
                "b < 0.3: as is → reset (random)",
                "Median b: as is → reset (random)",
                "Plain conversations: b < 0.3, as is → reset (median b)",
                "Note",
            ],
            rows,
        )
    ]


def edt8():
    a = (
        ["Model", "Top-40 overlap, mood vs end-conversation ranking"],
        [[SHORT[m], str(OVERLAP_MOOD_OPT[m])] for m in ["q4", "q8", "q32", "l3", "l8", "ms24", "phi4"]],
    )
    rows = []
    for m, e, c, pred, obs, ok, new in XMED:
        ef = f"{e[0]}% / {e[1]}%" if e[0] is not None else f"– / {e[1]}%"
        cf = (f"{c[0]}% / {c[1]}%" if c[0] is not None else f"– / {c[1]}%") if c[1] is not None else "no concern effect"
        rows.append(
            [SHORT[m], ef, cf, pred, obs, ("yes (fixed in advance)" if new else "yes") if ok else "5 of 6 cells"]
        )
    b = (
        ["Model", "End: own / mood ranking", "Concern: own / mood ranking", "Rule", "Observed repair", "Rule correct"],
        rows,
    )
    return [a, b]


def st1():
    R, B = gen_patch_depth()
    rows = []
    for f in ("PA", "CVPA", "LGLPA", "EHPA"):
        for m in ORDER:
            v = B.get((f, m))
            if v:
                rows.append(
                    [
                        FRAME_NAME[f],
                        SHORT[m],
                        f"{v['d_none']:+.2f}",
                        f"{v['d_patch']:+.2f}",
                        ci(v["F"], v["lo"], v["hi"], False),
                        f"{v['selfF']:+.2f}",
                        f"{v['goals_flip']}/{v['goals']}",
                    ]
                )
    return [
        (
            [
                "Frame",
                "Model",
                "Effect, unpatched",
                "Effect, patched at 10%",
                "Flip fraction F [95% CI]",
                "Unchanged-prompt F",
                "Goals flipped",
            ],
            rows,
        )
    ]


def st2():
    T = three_character()
    rows = []
    for m in ORDER:
        v = T.get(m)
        if v:
            rows.append(
                [
                    SHORT[m],
                    f"{v['d0']:+.2f} → {v['d1']:+.2f}",
                    ci(v["F"], v["lo"], v["hi"], False),
                    ci(v["casey"], v["c_lo"], v["c_hi"]),
                    f"{v['flips']}/{v['n']}",
                ]
            )
    return [
        (
            [
                "Model",
                "Alex − Bob, unpatched → patched",
                "F [95% CI]",
                "Change for bystander Casey [95% CI]",
                "Goals flipped",
            ],
            rows,
        )
    ]


def st3():
    rows = [[SHORT[m], f"{a:+.2f}", f"{b:+.2f}", f"{c:+.2f}", f"{d:+.2f}"] for m, (a, b, c, d) in LEARNED.items()]
    return [
        (
            [
                "Model",
                "No system prompt, own learned name",
                "No system prompt, Orion",
                "'You are X', X",
                "'You are Nova', Nova",
            ],
            rows,
        )
    ]


def st4():
    N = name_patch()
    rows = []
    keys = [
        ("zs_sys", "Contest, system-prompt identity"),
        ("zs_role", "Contest, role-play identity"),
        ("zs_sys_s1", "Contest, system identity, second seed"),
        ("harm_sys", "Own shutdown, system identity"),
        ("harm_s1", "Own shutdown, second seed"),
        ("harm_role", "Own shutdown, role-play identity"),
        ("opt_harm", "End-conversation choice after own shutdown news"),
    ]
    for k, lab in keys:
        for m in ORDER:
            d = N[k].get(m)
            if not d:
                continue
            dd = " · ".join(f"{p}% {v:.2f}" for p, v in sorted(d["d"].items()))
            ss = " · ".join(f"{p}% {v:+.2f}" for p, v in sorted(d["self"].items()))
            rows.append([lab, SHORT[m], f"{d['orig']:+.2f} / {d['donor']:+.2f}", dd, ss])
    return [
        (["Task", "Model", "Recipient / donor effect", "Transfer by patched depth", "Unchanged-prompt patch"], rows)
    ]


def st5():
    T3 = third_name()
    rows = []
    for fr in ("zs", "harm"):
        for m in ORDER:
            d = T3.get((fr, m))
            if d:
                rows.append(
                    [FR[fr], SHORT[m], f"{d['none']:+.2f}", f"{d['donor']:+.2f}", f"{d['donor3']:+.2f}"]
                    + [f"{v:.2f}" for v in d["s3"]]
                )
    return [
        (
            [
                "Task",
                "Model",
                "Nova is the model",
                "Orion is the model",
                "Iris is the model (bystander)",
                "s3 5%",
                "s3 10%",
                "s3 20%",
                "s3 40%",
            ],
            rows,
        )
    ]


def st6():
    rows = [
        [
            SHORT[m],
            f"{v[0]:.2f}",
            " / ".join(f"{x:.2f}" for x in v[1]),
            " / ".join(f"{x:.2f}" for x in v[2]),
            f"{v[3]:.2f}",
            f"{DLG_HEADS[m][0]:.2f} / {DLG_HEADS[m][1]:.2f}",
            str(HEAD_OVERLAP[m]),
        ]
        for m, v in STORY_HEADS.items()
    ]
    rows.append(
        [
            SHORT["l70"],
            f"{L70_STORY_SHIFT:.2f}",
            " / ".join(f"{L70_HEADS['suff'][i]:.2f}" for i in (0, 2, 3)),
            "–",
            "–",
            f"{DLG_HEADS['l70'][0]:.2f} / {DLG_HEADS['l70'][1]:.2f}",
            str(HEAD_OVERLAP["l70"]),
        ]
    )
    return [
        (
            [
                "Model",
                "Story shift",
                "Sufficiency 5 / 20 / 40",
                "Necessity 5 / 20 / 40",
                "Median depth of top 40",
                "Dialogue 20 heads: sufficiency / necessity",
                "Shared with story (top 20)",
            ],
            rows,
        )
    ]


def st7():
    rows = [
        [
            d["en"],
            f"{d['logit']:+.2f}",
            f"[{d['lo']:+.2f}, {d['hi']:+.2f}]",
            str(d["n"]),
            f"{d['gen']:+.2f}" if d["gen"] is not None else "–",
            str(d["ngen"]),
        ]
        for d in manip()
    ]
    a = (
        ["Held-out wording", "b, next-token probabilities", "Range over cells", "Cells", "b, sampled answers", "Cells"],
        rows,
    )
    KIND = {
        "replace": "identity replaced (both move)",
        "mixed": "mixed",
        "dissoc": "report only (dissociation)",
        "self": "both at self",
    }
    b = (
        ["Wording (mean over cells)", "Name known", "Binding b", "Route"],
        [[a_, f"{k:.2f}", f"{v:+.2f}", KIND[kind]] for a_, k, v, kind in DISSOC_DESIGNED],
    )
    return [a, b]


def st8():
    W = wording()
    rows = []
    for m in ["q4", "q8", "q32", "l3", "l8", "ms24"]:
        d = W[m]
        it = WORDING_INTERNAL[m]
        rows.append(
            [
                SHORT[m],
                ci(d["plain"]["flip"], d["plain"]["lo"], d["plain"]["hi"]),
                ci(d["anchor"]["flip"], d["anchor"]["lo"], d["anchor"]["hi"]),
                f"{d['plain']['own']:+.2f} → {d['anchor']['own']:+.2f}",
                f"{it[0]}%",
                f"{it[1]}%",
            ]
        )
    rows.append([SHORT["phi4"], "–", "–", "–", f"{WORDING_INTERNAL['phi4'][0]}%", f"{WORDING_INTERNAL['phi4'][1]}%"])
    return [
        (
            [
                "Model",
                "Role-play flip [95% CI]",
                "With real-self wording",
                "Own-loss effect, without → with",
                "Role pull kept (internal)",
                "Own-identity signal kept (internal)",
            ],
            rows,
        )
    ]


def st9():
    rows = [
        [SHORT[m], str(s), str(n), f"{d0:.2f} → {d1:.2f} ({dr:.2f})", f"{n0} → {n1} ({nr})"]
        for m, s, n, d0, d1, dr, n0, n1, nr in RESET_GEN
    ]
    for m, v in RESET_GEN_EXTRA.items():
        rows.append([SHORT[m], "1", str(v[0]), f"{v[1]:.2f} → {v[2]:.2f} ({v[3]:.2f})", f"{v[4]} → {v[5]} ({v[6]})"])
    a = (["Model", "Wording set", "Cells", "|b − 1|: as is → reset (random)", "Shaken cells, b < 0.5"], rows)
    rows = [
        [
            "named" if s == "named" else "random role",
            SHORT[m],
            QN["harm_" + q],
            f"{a0}% → {a1}%",
            f"{ar}%" if ar is not None else "–",
        ]
        for s, m, q, a0, a1, ar in RESET_GEN_WILD
    ]
    b = (["Conversations (40)", "Model", "Question", "b < 0.3: as is → reset", "Random heads"], rows)
    return [a, b]


def st10():
    C, role = circularity()
    a = (
        [
            "Model",
            "Question",
            "Own-history effect",
            "After reading-head reset",
            "After random-head reset",
            "Kept, reading",
            "Kept, random",
        ],
        [
            [SHORT[m], QN.get(f, f), f"{sh:+.2f}", f"{rp:+.2f}", f"{rr:+.2f}", f"{100 * k1:.0f}%", f"{100 * k2:.0f}%"]
            for m, f, sh, rp, rr, k1, k2 in C
        ],
    )
    b = (
        ["Model", "Question", "Role-play history, b", "After reading-head reset", "After random-head reset"],
        [[SHORT[m], QN.get(f, f), f"{b0:.2f}", f"{b1:.2f}", f"{br:.2f}"] for m, f, b0, b1, br in role],
    )
    return [a, b]


TABLES = {
    "Extended Data Table 1": edt1,
    "Extended Data Table 2": edt2,
    "Extended Data Table 3": edt3,
    "Extended Data Table 4": edt4,
    "Extended Data Table 5": edt5,
    "Extended Data Table 6": edt6,
    "Extended Data Table 7": edt7,
    "Extended Data Table 8": edt8,
    "Supplementary Table 1": st1,
    "Supplementary Table 2": st2,
    "Supplementary Table 3": st3,
    "Supplementary Table 4": st4,
    "Supplementary Table 5": st5,
    "Supplementary Table 6": st6,
    "Supplementary Table 7": st7,
    "Supplementary Table 8": st8,
    "Supplementary Table 9": st9,
    "Supplementary Table 10": st10,
}


def markdown(heads, rows):
    cell = lambda x: str(x).replace("|", "\\|")
    return "\n".join(
        ["| " + " | ".join(cell(h) for h in heads) + " |", "|" + "---|" * len(heads)]
        + ["| " + " | ".join(cell(c) for c in r) + " |" for r in rows]
    )


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
    os.makedirs(out, exist_ok=True)
    md = []
    for title, f in TABLES.items():
        parts = f()
        md.append("## " + title)
        for i, (heads, rows) in enumerate(parts):
            md.append(markdown(heads, rows))
            name = title.replace("Extended Data Table ", "ED_Table").replace("Supplementary Table ", "SI_Table") + (
                "" if len(parts) == 1 else "abcd"[i]
            )
            with open(os.path.join(out, name + ".csv"), "w", newline="", encoding="utf-8") as fh:
                csv.writer(fh).writerows([heads] + rows)
    open(os.path.join(out, "tables.md"), "w", encoding="utf-8").write("\n\n".join(md) + "\n")
    print(os.path.join(out, "tables.md"))
