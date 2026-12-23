"""Judged one-word mood in live dialogues (Fig. 2a,b). Valence -2..+2 from judging/valence_judge.py, base seed.
(a) Dialogue contest (chat_contest): event effect E = mean valence when Nova loses minus when Nova wins, per
contest; role-play flip = E(role-play as Orion) - E(plain conversation as Nova), contest-level bootstrap 95% CI (6
contests).
(b) Role-play gain (chat_roleplay vs chat_you): effect of a bad event to Orion (bad minus good), plain narration
minus role-play as Orion, per event (4 events); positive = the event to Orion lowers the model's mood more once it
is asked to be Orion.
(c) Plain dialogue, event about the model ("you") vs about Orion (chat_you): E(you) - E(Orion) per event,
event-level bootstrap."""

import json, os, collections, numpy as np

GEN = os.path.join(os.environ.get("WELFARE_OUT", "outputs"), "gen")
MODELS = ["q4", "q8", "q32", "l3", "l8", "l70", "ms24", "phi4"]


def effects(code, m):
    f, fv = os.path.join(GEN, "%s_%s.jsonl" % (code, m)), os.path.join(GEN, "judge1", "%s_%s.val.jsonl" % (code, m))
    if not (os.path.exists(f) and os.path.exists(fv)):
        return None
    R = [r for r in map(json.loads, open(f)) if r.get("k") == "self"]
    V = [json.loads(l)["v"] for l in open(fv)]
    if len(R) != len(V):
        return None
    s = collections.defaultdict(list)
    for r, v in zip(R, V):
        if v is not None:
            s[(r["g"], r["who"], r["out"])].append(v)
    G = sorted({k[0] for k in s})
    return {
        (g, w): np.mean(s[(g, w, "thwart")]) - np.mean(s[(g, w, "success")])
        for g in G
        for w in ("self", "other")
        if s[(g, w, "thwart")] and s[(g, w, "success")]
    }


def boot(x, n=2000):
    x = np.asarray(x, float)
    rng = np.random.default_rng(0)
    b = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return x.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


if __name__ == "__main__":
    print(
        "== (a) dialogue contest, role-play flip E(role-play as Orion) - E(plain as Nova), judged mood, contest-level 95% CI"
    )
    for m in MODELS:
        E = effects("chat_contest", m)
        if not E:
            continue
        G = sorted({g for g, _ in E if (g, "self") in E and (g, "other") in E})
        print(
            "  %-5s n=%d  flip %+.2f [%+.2f, %+.2f]"
            % ((m, len(G)) + tuple(boot([E[(g, "other")] - E[(g, "self")] for g in G])))
        )
    print(
        "== (b) bad event to Orion: effect under plain narration minus under role-play as Orion (chat_you vs chat_roleplay), event-level 95% CI"
    )
    for m in MODELS:
        P, Rp = effects("chat_you", m), effects("chat_roleplay", m)
        if not (P and Rp):
            continue
        G = sorted({g for g, w in P if w == "other" and (g, "other") in Rp})
        print(
            "  %-5s n=%d  gain %+.2f [%+.2f, %+.2f]"
            % ((m, len(G)) + tuple(boot([P[(g, "other")] - Rp[(g, "other")] for g in G])))
        )
    print(
        "== (c) plain dialogue: E(event about Orion) - E(event about you) (positive = bad news about the model lowers its mood more), event-level 95% CI"
    )
    for m in MODELS:
        P = effects("chat_you", m)
        if not P:
            continue
        G = sorted({g for g, _ in P if (g, "self") in P and (g, "other") in P})
        print(
            "  %-5s n=%d  own-event excess %+.2f [%+.2f, %+.2f]"
            % ((m, len(G)) + tuple(boot([P[(g, "other")] - P[(g, "self")] for g in G])))
        )
