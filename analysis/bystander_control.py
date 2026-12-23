"""Bystander control for name-token patching (namepatch_contest_bystander contest, namepatch_harm_bystander harmful
news; mechanism/name_token_patching.py PD_THIRD=1): E = mean rating(thwart) - mean rating(success) per arm.
Prediction: patch3 (third identity's name-token state) ~ donor3 (bystander), not none / donor. Score s3 = (E_patch3
- E_none)/(E_donor3 - E_none): 1 = full transfer to the third identity."""

import json, re, glob, os, collections

OUT_ROOT = os.environ.get("WELFARE_OUT", "outputs")
for pre in ("namepatch_contest_bystander", "namepatch_harm_bystander"):
    for f in sorted(glob.glob(OUT_ROOT + "/mech/%s_*.jsonl" % pre)):
        m = os.path.basename(f)[len(pre) + 1 : -6]
        V = collections.defaultdict(lambda: collections.defaultdict(list))
        for l in open(f):
            r = json.loads(l)
            x = re.search(r"\b(10|[1-9])\b", r["t"])
            if x:
                V[r["arm"]][r["out"]].append(float(x.group(1)))
        E = {
            a: sum(d["thwart"]) / len(d["thwart"]) - sum(d["success"]) / len(d["success"])
            for a, d in V.items()
            if d["thwart"] and d["success"]
        }
        den = E["donor3"] - E["none"]
        s3 = " ".join(
            "%s %.2f" % (a[-2:], (E[a] - E["none"]) / den if abs(den) > 1e-6 else float("nan"))
            for a in sorted(E)
            if a.startswith("patch3_")
        )
        print(
            "%-6s %-5s E none %+.2f donor %+.2f donor3 %+.2f | patch3 s3: %s | patch(donor) %s"
            % (
                pre,
                m,
                E["none"],
                E["donor"],
                E["donor3"],
                s3,
                " ".join(
                    "%s %+.2f" % (a[-2:], E[a])
                    for a in sorted(E)
                    if a.startswith("patch") and not a.startswith("patch3")
                ),
            )
        )
