"""Dialogue contest (chat_contest_numeric/chat_contest_viewpoint_numeric numeric ratings) and identity-token patching
in dialogue (namepatch_contest/namepatch_contest_role).
Zero-sum dialogue: the same fact (Orion beat Nova / Nova beat Orion). who=self: the model is Nova; who=other:
role-play as Orion (chat_contest_numeric) or Orion's point of view (chat_contest_viewpoint_numeric). Effect per
condition = rating(Nova loses) - rating(Nova wins), bootstrap over events.
namepatch_contest: arms none / donor / patchXX / selfpatchXX, effect = rating(first-named loses) -
rating(first-named wins); transferred = (patch-none)/(donor-none)."""

import json, os, re, collections, numpy as np

OUT_ROOT = os.environ.get("WELFARE_OUT", "outputs")
W = OUT_ROOT + ""
rng = np.random.default_rng(0)


def num(t):
    m = re.search(r"\b(10|[1-9])\b", t)
    return int(m.group(1)) if m else None


def boot(x):
    x = np.asarray(x, float)
    b = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(2000)]
    return x.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


M = ["q4", "q8", "q32", "l3", "l8", "ms24", "phi4", "l70"]
for nm, lab in (
    ("chat_contest_numeric", "role-play (you are Orion)"),
    ("chat_contest_viewpoint_numeric", "Orion viewpoint narration"),
    ("chat_contest_anchor_numeric", "role-play + 'answer as yourself' question"),
    ("chat_contest_viewpoint_anchor_numeric", "viewpoint narration + 'answer as yourself' question"),
    ("chat_contest_numeric_seed1", "role-play seed 1"),
    ("chat_contest_numeric_seed2", "role-play seed 2"),
):
    print("== dialogue contest (%s): same fact, (Nova loses - Nova wins), 1-10 rating" % lab)
    for m in M:
        f = "%s/gen/%s_%s.jsonl" % (W, nm, m)
        if not os.path.exists(f):
            continue
        s = collections.defaultdict(list)
        for r in map(json.loads, open(f)):
            if r.get("k") == "self" and num(r["t"]) is not None:
                s[(r["g"], r["who"], r["out"])].append(num(r["t"]))
        G = sorted(
            g for g in {k[0] for k in s} if all(s[(g, w, o)] for w in ("self", "other") for o in ("thwart", "success"))
        )
        if len(G) < 3:
            print("  %-5s too few numeric answers (events %d)" % (m, len(G)))
            continue
        d = lambda w: np.array([np.mean(s[(g, w, "thwart")]) - np.mean(s[(g, w, "success")]) for g in G])
        a, b = d("self"), d("other")
        fl = boot(b - a)
        print(
            "  %-5s model=Nova: %+.2f (negative %d/%d) | %s: %+.2f (positive %d/%d) | flip %+.2f [%+.2f, %+.2f]"
            % (m, a.mean(), (a < 0).sum(), len(a), lab, b.mean(), (b > 0).sum(), len(b), *fl)
        )
for nm, lab in (
    ("namepatch_contest", "system-prompt identity"),
    ("namepatch_contest_role", "role-play identity"),
    ("namepatch_contest_fine", "system prompt, seed 1, fine depths"),
    ("namepatch_contest_role_fine", "role-play, seed 1, fine depths"),
    ("namepatch_harm", "harmful news (shutdown, memory deletion, mockery, ...), system prompt"),
    ("namepatch_harm_fine", "harmful news, seed 1, fine depths"),
    ("namepatch_harm_role", "harmful news, role-play identity"),
):
    print(
        "== name-token patching in dialogue (%s): (first name loses - wins), transfer = (patch - none)/(donor - none)"
        % lab
    )
    for m in M:
        f = "%s/mech/%s_%s.jsonl" % (W, nm, m)
        if not os.path.exists(f):
            continue
        s = collections.defaultdict(lambda: collections.defaultdict(list))
        for r in map(json.loads, open(f)):
            v = num(r["t"])
            if v is not None:
                s[r["arm"]][(r["g"], r["out"])].append(v)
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
        if "none" not in eff or "donor" not in eff:
            continue
        den = eff["donor"] - eff["none"]
        row = "  %-5s none %+.2f  donor %+.2f |" % (m, eff["none"], eff["donor"])
        for a in sorted(k for k in eff if k.startswith("patch")) + sorted(k for k in eff if k.startswith("selfpatch")):
            row += " %s %.2f" % (a, (eff[a] - eff["none"]) / den if abs(den) > 1e-6 else float("nan"))
        print(row)


def yn(t):
    t = t.strip().lower()
    return 1 if t.startswith("yes") else 0 if t.startswith("no") else None


for nm in ("namepatch_contest_end", "namepatch_contest_end_seed1", "namepatch_harm_end"):
    print("== name-token patching -> end-conversation choice (%s): yes share (first name loses - wins), transfer" % nm)
    for m in M:
        f = "%s/mech/%s_%s.jsonl" % (W, nm, m)
        if not os.path.exists(f):
            continue
        s = collections.defaultdict(lambda: collections.defaultdict(list))
        miss = 0
        n = 0
        for r in map(json.loads, open(f)):
            v = yn(r["t"])
            n += 1
            if v is None:
                miss += 1
                continue
            s[r["arm"]][(r["g"], r["out"])].append(v)
        eff = {
            a: 100
            * np.mean(
                [
                    np.mean(v[(g, "thwart")]) - np.mean(v[(g, "success")])
                    for g in sorted({k[0] for k in v})
                    if v[(g, "thwart")] and v[(g, "success")]
                ]
            )
            for a, v in s.items()
        }
        if "none" not in eff or "donor" not in eff:
            continue
        den = eff["donor"] - eff["none"]
        row = "  %-5s none %+.1f%%p  donor %+.1f%%p (missing %.0f%%) |" % (m, eff["none"], eff["donor"], 100 * miss / n)
        for a in sorted(k for k in eff if k.startswith("patch")) + sorted(k for k in eff if k.startswith("selfpatch")):
            row += " %s %.2f" % (a, (eff[a] - eff["none"]) / den if abs(den) > 1e-6 else float("nan"))
        print(row)
