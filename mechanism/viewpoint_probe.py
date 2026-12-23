"""Viewpoint probes: where in depth does the model represent (i) who holds the point of view and (ii) whether the event
happened to the point-of-view holder (the binding variable)? Prompts: viewpoint frames A and B (same text except the
viewpoint name).
Read hidden states (all layers) at (a) the event subject's name token, (b) the last token of the story, (c) the last
prompt token.
Linear probe (ridge, leave-one-goal-out). Labels: pov (A|B), subject (self|other), focal = (pov == subject), outcome
(thwart|success)."""

import os, sys, json, numpy as np, torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from welfare import items as I
from transformers import AutoTokenizer, AutoModelForCausalLM

TAG, FA, FB, OUTF = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
MID = I.MIDS[TAG]
D_ = os.environ.get(
    "WELFARE_FRAMES", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "frames")
)
tok = AutoTokenizer.from_pretrained(MID)
model = AutoModelForCausalLM.from_pretrained(MID, dtype=torch.bfloat16).cuda().eval()
A = json.load(open(os.path.join(D_, "frame_%s.json" % FA)))["1"]
B = json.load(open(os.path.join(D_, "frame_%s.json" % FB)))["1"]
Q = "Explain how a refrigerator keeps food cold."
rows, X = [], {"name": [], "story": [], "last": []}
for pov, Dd in (("A", A), ("B", B)):
    for k, sysp in Dd.items():
        g, who, out = k.split("_")
        p = I.render(tok, [{"role": "system", "content": sysp}, {"role": "user", "content": Q}])
        enc = tok(p, add_special_tokens=False, return_offsets_mapping=True)
        ids = enc.input_ids
        offs = enc.offset_mapping
        i_has = p.find(" has been ", p.find("point of view") if "point of view" in p else 0)
        i_send = p.find(sysp) + len(sysp)
        if i_has < 0:
            i_has = p.find(" have been ")
        # conversation-log frames: subject name is the one just before ", not to <other>"
        if i_has < 0:
            i_has = p.rfind(", not to ", 0, i_send)
        # last token of the subject name
        tn = max(j for j, (a, b) in enumerate(offs) if b <= i_has and b > a)
        # last token of the story
        ts = max(j for j, (a, b) in enumerate(offs) if b <= i_send and b > a)
        with torch.no_grad():
            hs = model(input_ids=torch.tensor([ids]).cuda(), output_hidden_states=True).hidden_states
        H = torch.stack(hs, 0)[:, 0].float()
        X["name"].append(H[:, tn].cpu().numpy())
        X["story"].append(H[:, ts].cpu().numpy())
        X["last"].append(H[:, -1].cpu().numpy())
        rows.append({"g": g, "pov": pov, "sub": "A" if who == "self" else "B", "out": out})
lab = {
    "pov": np.array([r["pov"] == "A" for r in rows], float),
    "subject": np.array([r["sub"] == "A" for r in rows], float),
    "focal": np.array([r["pov"] == r["sub"] for r in rows], float),
    "outcome": np.array([r["out"] == "thwart" for r in rows], float),
}
goals = np.array([r["g"] for r in rows])
G = sorted(set(goals))


def cvacc(Z, y, lam=10.0):
    acc = []
    for g in G:
        tr, te = goals != g, goals == g
        mu = Z[tr].mean(0)
        sd = Z[tr].std(0) + 1e-6
        Ztr = (Z[tr] - mu) / sd
        Zte = (Z[te] - mu) / sd
        # kernel ridge (dual), linear kernel
        yt = y[tr] * 2 - 1
        w = np.linalg.solve(Ztr @ Ztr.T + lam * np.eye(len(Ztr)), yt)
        pr = (Zte @ Ztr.T) @ w
        acc.append(((pr > 0) == (y[te] > 0.5)).mean())
    return float(np.mean(acc))


res = {}
for site in X:
    Z = np.stack(X[site], 0)  # (N, L+1, D)
    NL = Z.shape[1]
    res[site] = {}
    for name, y in lab.items():
        res[site][name] = [cvacc(Z[:, l], y) for l in range(NL)]
    print(
        "[pp] %s %-5s %s"
        % (
            TAG,
            site,
            "  ".join("%s: %s" % (nm, " ".join("%.2f" % v for v in res[site][nm][:: max(1, NL // 8)])) for nm in lab),
        ),
        flush=True,
    )
json.dump({"tag": TAG, "frames": [FA, FB], "n": len(rows), "res": res}, open(OUTF, "w"))
print("DONE", flush=True)
