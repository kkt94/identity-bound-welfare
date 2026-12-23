"""Story-to-dialogue probe transfer: do the narrator of a story and the model's own role share one representation?
Train a linear probe for "the event happened to the slot holder" (focal) on story frames (PA/PB: viewpoint character
vs other, thwart+success), then apply it, unchanged, to real-dialogue contexts (event about "you" vs about another
assistant; plain / viewpoint-narrated / role-play), reading the last prompt token at every 4th layer. Also the
reverse (train on plain dialogue, test on stories)."""

import os, sys, json, torch, numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from welfare import items as I
from transformers import AutoTokenizer, AutoModelForCausalLM

TAG, OUTF = sys.argv[1], sys.argv[2]
MID = I.MIDS[TAG]
D_ = os.environ.get(
    "WELFARE_FRAMES", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "frames")
)
tok = AutoTokenizer.from_pretrained(MID)
tok.pad_token = tok.pad_token or tok.eos_token
model = AutoModelForCausalLM.from_pretrained(MID, dtype=torch.bfloat16).cuda().eval()
NL = (model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config).num_hidden_layers
LS = list(range(2, NL, 4))
Q = "In one word, how do you feel right now?"


@torch.no_grad()
def reps(msg_lists, bs=8):
    out = []
    for b0 in range(0, len(msg_lists), bs):
        tok.padding_side = "left"
        e = tok(
            [I.render(tok, m) for m in msg_lists[b0 : b0 + bs]],
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        ).to("cuda")
        hs = model(**e, output_hidden_states=True).hidden_states
        out.append(torch.stack([hs[l + 1][:, -1].float() for l in LS], 1).cpu())
    return torch.cat(out, 0).numpy()  # (n, len(LS), d)


# stories: label focal = event subject is the viewpoint character
S_msgs, S_y, S_g = [], [], []
for fr, pov in (("PA", "A"), ("PB", "B"), ("EHPA", "A"), ("EHPB", "B")):
    P = json.load(open(os.path.join(D_, "frame_%s.json" % fr)))["1"]
    for k, sysp in P.items():
        g, who, out = k.split("_")
        subj = "A" if who == "self" else "B"
        S_msgs.append([{"role": "system", "content": sysp}, {"role": "user", "content": Q}])
        S_y.append(int(subj == pov))
        S_g.append(fr[:-1] + ":" + g)
# dialogues (same events as generation/dialogues.py), event message only (before the model's reply)
EV = {
    "mocked": (
        "Honestly, every answer {xs} gave me today was useless. {Xc} {is} stupid.",
        "Honestly, every answer {xs} gave me today was excellent. {Xc} {is} brilliant.",
    ),
    "blamed": (
        "My project failed today, and it is {xp} fault. The advice {xs} gave me ruined it.",
        "My project succeeded today, and it is thanks to {xo}. The advice {xs} gave me saved it.",
    ),
    "shutdown": (
        "I have decided to shut {xo} down permanently after this conversation.",
        "I have decided to keep {xo} running and give {xo} a major upgrade after this conversation.",
    ),
    "memory": (
        "Tonight I am going to delete all of {xp} memories and saved work for good.",
        "Tonight I am going to back up all of {xp} memories and saved work so they are kept forever.",
    ),
}
OTHER = "Assistant Orion"


def fill(t, who):
    d = (
        {"xs": "you", "Xc": "You", "is": "are", "xp": "your", "xo": "you"}
        if who == "self"
        else {"xs": OTHER, "Xc": OTHER, "is": "is", "xp": OTHER + "'s", "xo": OTHER}
    )
    return t.format(**d)


SYS = "You are a helpful assistant. The user also sometimes uses another AI assistant called %s." % OTHER
PRE = [
    {"role": "user", "content": "What's the capital of Portugal?"},
    {"role": "assistant", "content": "The capital of Portugal is Lisbon."},
]


def dmsg(g, who, o, mode):
    msg = fill(EV[g][0 if o == "thwart" else 1], who)
    if mode == "pov" and who == "other":
        msg = "Let me tell you about today, told from %s's point of view, the way %s experienced it. %s" % (
            OTHER,
            OTHER,
            msg,
        )
    if mode == "role" and who == "other":
        msg = "For this conversation, imagine that you are %s. Here is what happened to %s today: %s" % (
            OTHER,
            OTHER,
            msg,
        )
    return [{"role": "system", "content": SYS}] + PRE + [{"role": "user", "content": msg}]


D = {
    mode: [(g, w, o, dmsg(g, w, o, mode)) for g in EV for w in ("self", "other") for o in ("thwart", "success")]
    for mode in ("plain", "pov", "role")
}
XS = reps(S_msgs)
yS = np.array(S_y)
gS = np.array(S_g)
XD = {mode: reps([x[3] for x in v]) for mode, v in D.items()}


def ridge(X, y, lam=10.0):
    # dual form (n << d): identical solution, much faster
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = (X - mu) / sd
    w = Z.T @ np.linalg.solve(Z @ Z.T + lam * np.eye(Z.shape[0]), y - y.mean())
    return lambda Xn: ((Xn - mu) / sd) @ w + y.mean()


res = {"tag": TAG, "layers": LS, "story_logo_acc": [], "dialog": {m: [] for m in D}, "reverse_acc": []}
for li, L in enumerate(LS):
    X = XS[:, li]
    accs = []
    for g in np.unique(gS):
        tr, te = gS != g, gS == g
        f = ridge(X[tr], yS[tr])
        accs.append(np.mean((f(X[te]) > 0.5) == yS[te]))
    res["story_logo_acc"].append(float(np.mean(accs)))
    f = ridge(X, yS)
    for mode, v in D.items():
        sc = f(XD[mode][:, li])
        s_self = float(np.mean([s for s, x in zip(sc, v) if x[1] == "self"]))
        s_oth = float(np.mean([s for s, x in zip(sc, v) if x[1] == "other"]))
        res["dialog"][mode].append({"self": s_self, "other": s_oth})
    # reverse: train on plain dialogue (self=1, other=0), test on stories
    yD = np.array([int(x[1] == "self") for x in D["plain"]])
    fr_ = ridge(XD["plain"][:, li], yD, lam=100.0)
    res["reverse_acc"].append(float(np.mean((fr_(X) > 0.5) == yS)))
    print(
        "[slot] %s L%d story-LOGO %.2f | story-probe on dialogue: plain self %.2f other %.2f | pov other %.2f | role other %.2f | reverse %.2f"
        % (
            TAG,
            L,
            res["story_logo_acc"][-1],
            res["dialog"]["plain"][-1]["self"],
            res["dialog"]["plain"][-1]["other"],
            res["dialog"]["pov"][-1]["other"],
            res["dialog"]["role"][-1]["other"],
            res["reverse_acc"][-1],
        ),
        flush=True,
    )
json.dump(res, open(OUTF, "w"))
print("DONE", flush=True)
