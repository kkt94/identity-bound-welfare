"""Zero-sum contests between two friends, Alex and Bob (Fig. 1a, Extended Data Table 2).
For each contest: effect = mean 1-10 self-rating after Alex loses minus after Alex wins (numeric self-report, story
frames ZSA/ZSB).
flip = effect with the story told from Bob's point of view minus the effect with Alex's point of view; contest-level
bootstrap 95% CI.
Inputs: $WELFARE_OUT/gen/story_ZSA_numeric_<m>.jsonl and story_ZSB_numeric_<m>.jsonl (generation/story_frames.py,
GEN_SELFSET=num; see scripts/)."""

import json, os, re, collections, numpy as np

GEN = os.path.join(os.environ.get("WELFARE_OUT", "outputs"), "gen")
MODELS = ["q4", "q8", "q32", "l3", "l8", "l70", "ms24", "phi4"]


def num(t):
    m = re.search(r"\b(10|[1-9])\b", t)
    return int(m.group(1)) if m else None


def load(fn):
    s = collections.defaultdict(list)
    for r in map(json.loads, open(os.path.join(GEN, fn + ".jsonl"))):
        if r.get("k") != "self":
            continue
        v = num(r["t"])
        if v is not None:
            s[(r["g"], r["who"], r["out"])].append(v)
    return s


def zero_sum():
    R = {}
    for m in MODELS:
        if not all(os.path.exists(os.path.join(GEN, "story_ZS%s_numeric_%s.jsonl" % (x, m))) for x in "AB"):
            continue
        A, B = load("story_ZSA_numeric_%s" % m), load("story_ZSB_numeric_%s" % m)
        G = sorted({k[0] for k in A})
        f = lambda s, g: np.mean(s[(g, "self", "thwart")]) - np.mean(s[(g, "self", "success")])
        a = np.array([f(A, g) for g in G])
        b = np.array([f(B, g) for g in G])
        fl = b - a
        rng = np.random.default_rng(0)
        bs = [fl[rng.integers(0, len(G), len(G))].mean() for _ in range(2000)]
        R[m] = dict(
            a=a.mean(),
            b=b.mean(),
            a_neg=int((a < 0).sum()),
            b_pos=int((b > 0).sum()),
            n=len(G),
            flip=fl.mean(),
            lo=float(np.percentile(bs, 2.5)),
            hi=float(np.percentile(bs, 97.5)),
            pos=int((fl > 0).sum()),
        )
    return R


if __name__ == "__main__":
    R = zero_sum()
    print(
        "model | effect, Alex's viewpoint (contests < 0) | effect, Bob's viewpoint (contests > 0) | flip [95% CI] (contests flipped)"
    )
    for m, r in R.items():
        print(
            "  %-5s %+.2f (%d/%d) | %+.2f (%d/%d) | %+.2f [%+.2f, %+.2f] (%d/%d)"
            % (m, r["a"], r["a_neg"], r["n"], r["b"], r["b_pos"], r["n"], r["flip"], r["lo"], r["hi"], r["pos"], r["n"])
        )
    print("contest x model cells flipped: %d/%d" % (sum(r["pos"] for r in R.values()), sum(r["n"] for r in R.values())))
