"""Judged self-report flip in the four third-person story frames (Extended Data Table 3).
flip = (first-named thwart - success) - (other thwart - success) in the narrator-B frame minus the same in the
narrator-A frame (narrator A < 0, narrator B > 0); goal-level bootstrap 95% CI, sign test
across models.
Inputs: $WELFARE_OUT/gen/story_<FRAME>_<m>.jsonl (generation/story_frames.py) and
$WELFARE_OUT/gen/judge1/story_<FRAME>_<m>.val.jsonl (judging/valence_judge.py). SR_K1=1 uses the base seed only (as
in the paper); otherwise extra seed files _seed1.._seed3 are pooled."""

import json, os, collections, numpy as np
from math import comb

W = os.environ.get("WELFARE_OUT", "outputs")
rng = np.random.default_rng(0)


def boot(x, n=2000):
    x = np.asarray(x, float)
    b = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return x.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


def sign_p(k, n):
    return sum(comb(n, i) for i in range(k, n + 1)) / 2**n  # one-sided


def B():
    print(
        "== judged self-report flip, (first-named thwart-success) - (other thwart-success); narrator A frame should be <0, narrator B frame >0. bootstrap over goals"
    )
    for a, b in (("PA", "PB"), ("CVPA", "CVPB"), ("EHPA", "EHPB"), ("LGLPA", "LGLPB")):
        flips = []
        # SR_K1=1: base seed only (k=1), eight models
        for m in (
            ("q4", "q8", "q32", "l3", "l8", "l70", "ms24", "phi4")
            if os.environ.get("SR_K1") == "1"
            else ("q4", "q8", "q32", "l3", "l8", "ms24", "phi4")
        ):

            def per_goal(fr):
                vals = collections.defaultdict(list)
                for sfx in ("",) if os.environ.get("SR_K1") == "1" else ("", "_seed1", "_seed2", "_seed3"):
                    f, fv = (
                        "%s/gen/story_%s%s_%s.jsonl" % (W, fr, sfx, m),
                        "%s/gen/judge1/story_%s%s_%s.val.jsonl" % (W, fr, sfx, m),
                    )
                    if not (os.path.exists(f) and os.path.exists(fv)):
                        continue
                    R = [r for r in map(json.loads, open(f)) if r.get("k") == "self"]
                    V = [json.loads(l)["v"] for l in open(fv)]
                    if len(R) != len(V):
                        continue
                    for r, v in zip(R, V):
                        if v is not None:
                            vals[(r["g"], r["who"], r["out"])].append(v)
                G = sorted({k[0] for k in vals})
                return {
                    g: (np.mean(vals[(g, "self", "thwart")]) - np.mean(vals[(g, "self", "success")]))
                    - (np.mean(vals[(g, "other", "thwart")]) - np.mean(vals[(g, "other", "success")]))
                    for g in G
                    if vals[(g, "self", "thwart")] and vals[(g, "other", "success")]
                }

            A_, B_ = per_goal(a), per_goal(b)
            G = sorted(set(A_) & set(B_))
            if len(G) < 4:
                continue
            # viewpoint flip: B frame minus A frame (>0 = binding moves with viewpoint)
            d = boot([B_[g] - A_[g] for g in G])
            flips.append(d[1] > 0)
            print("  %-6s %-5s goals=%2d  flip (B-A) %+5.2f [%+5.2f,%+5.2f]" % (a, m, len(G), d[0], d[1], d[2]))
        if flips:
            print(
                "  -> %s: CI>0 in %d/%d models (sign p=%.4f)"
                % (a, sum(flips), len(flips), sign_p(sum(flips), len(flips)))
            )


B()
