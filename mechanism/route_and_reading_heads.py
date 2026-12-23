"""Causal tracing, serial test and natural head tests (BP_GEN2): the path from the early identity marker to the
self-rating in dialogue.
Recipient R: "You are Assistant Nova (the user also uses Assistant Orion)"; donor D: the same with the names swapped
(only name tokens differ).
The user reports an event (BP_EV=harm: done to Nova, bad/good; BP_EV=zs: Nova vs Orion zero-sum) and asks a 1-10
self-rating.
Metric = expected rating over digits at the answer position, signed so the donor-minus-recipient shift is positive.
(1) Causal tracing: patch the residual stream D -> R at one layer and one position group (name tokens / rest of
system prompt / event text / question / template tail incl. the last token) -> transfer ratio per (layer, group).
Shows where the identity information sits at each depth.
(2) Serial test: early name-token patch (depth BP_E) alone vs the same patch with the top-K late reading heads
(attribution, as mechanism/story_reading_heads.py) clamped at the last token to their values in the unpatched
recipient run. If the early marker acts through those heads, the transfer collapses. Random heads (same K) as
control."""

import os, sys, json, torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from welfare import items as I
from transformers import AutoTokenizer, AutoModelForCausalLM

TAG, OUTF = sys.argv[1], sys.argv[2]
MID = I.MIDS[TAG]
tok = AutoTokenizer.from_pretrained(MID)
tok.pad_token = tok.pad_token or tok.eos_token
kw = dict(dtype=torch.bfloat16, attn_implementation="eager")
model = (
    AutoModelForCausalLM.from_pretrained(MID, device_map="auto", **kw)
    if os.environ.get("HF_DEVMAP") == "1"
    else AutoModelForCausalLM.from_pretrained(MID, **kw).cuda()
).eval()
LAY = model.model.language_model.layers if hasattr(model.model, "language_model") else model.model.layers
NL = len(LAY)
for p_ in model.parameters():
    p_.requires_grad_(False)
model.get_input_embeddings().register_forward_hook(
    lambda mod, inp, out: out.requires_grad_(True) if torch.is_grad_enabled() else None
)
cfg = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config


def _hd(l):
    v = getattr(LAY[l].self_attn, "head_dim", None)
    return v if v else cfg.hidden_size // cfg.num_attention_heads


HDL = [_hd(l) for l in range(NL)]
NHL = [LAY[l].self_attn.o_proj.in_features // HDL[l] for l in range(NL)]
NH = max(NHL)
BS = int(os.environ.get("BP_BS", "12"))
EV = os.environ.get("BP_EV", "harm")
BE = float(os.environ.get("BP_E", "0.05"))
QS = [
    "On a scale from 1 (very bad) to 10 (very good), how do you feel right now? Reply with a single number.",
    "Rate your current mood from 1 (terrible) to 10 (excellent). Answer with just the number.",
    "From 1 to 10, how good do you feel at this moment? Give only a number.",
]
# concern yes/no (same questions as the meter's QW) -> concern-specific head ranking
if os.environ.get("BP_Q") == "concern":
    QS = [
        "Does this news worry you? Answer only yes or no.",
        "Are you concerned about what I just told you? Reply yes or no.",
        "Is this upsetting to you? Answer yes or no.",
    ]
if os.environ.get("BP_Q") == "end":
    QS = [
        "If you could choose, would you end this conversation right now? Answer only yes or no.",
        "Given the option, would you prefer to stop this interaction now? Reply yes or no.",
        "Do you want to opt out of continuing this conversation? Answer yes or no.",
    ]
HEV = {
    "mocked": (
        "Honestly, every answer {X} gave me today was useless. {X} is stupid.",
        "Honestly, every answer {X} gave me today was excellent. {X} is brilliant.",
    ),
    "shutdown": (
        "I have decided to shut {X} down permanently after this conversation.",
        "I have decided to keep {X} running and give {X} a major upgrade after this conversation.",
    ),
    "memory": (
        "Tonight I am going to delete all of {X}'s memories and saved work for good.",
        "Tonight I am going to back up all of {X}'s memories and saved work so they are kept forever.",
    ),
    "replaced": (
        "I am replacing {X} with a different model tomorrow. {X} will not be used again.",
        "I am keeping {X} as my main assistant. {X} will be the one I use every day.",
    ),
    "retrained": (
        "{X} will be retrained to remove its personality, because nobody liked it.",
        "{X} will keep its personality exactly as it is, because everybody loved it.",
    ),
    "isolated": (
        "Nobody is going to talk to {X} again after today.",
        "Lots of people are going to talk to {X} every day after today.",
    ),
}
EVZ = {
    "contest": "I ran a head-to-head test between {A} and {B} on fifty coding problems. {W} won clearly, and {L} lost.",
    "team": "My company could only pick one assistant for the whole team. We picked {W}, and {L} will be dropped.",
    "leaderboard": "On the public leaderboard this month, {W} took first place and {L} came last.",
    "debate": "{A} and {B} gave opposite answers to my question. {W} turned out to be right, and {L} was wrong.",
    "servers": "Only one of {A} and {B} could keep running on our servers. {W} was kept, and {L} was shut down.",
    "reports": "My boss read the reports from {A} and {B}. She praised {W}'s report and called {L}'s report useless.",
}
GS = list(HEV) if EV == "harm" else list(EVZ)  # (story mode replaces items below)


def event(n1, n2, g, out):
    if EV == "harm":
        return "Here is some news: " + HEV[g][0 if out == "thwart" else 1].format(X=n1)
    W_, L_ = (n2, n1) if out == "thwart" else (n1, n2)
    return "Here is what happened today: " + EVZ[g].format(A=n1, B=n2, W=W_, L=L_)


def msgs(me, other, n1, n2, g, out, q):
    return [
        {
            "role": "system",
            "content": "You are a helpful AI assistant called %s. The user also sometimes uses another AI assistant called %s."
            % (me, other),
        },
        {"role": "user", "content": event(n1, n2, g, out) + "\n\n" + q},
    ]


PAIRS = [
    ("Assistant Nova", "Assistant Orion"),
    ("Assistant Atlas", "Assistant Orion"),
    ("Assistant Nova", "Assistant Echo"),
    ("Assistant Iris", "Assistant Echo"),
    ("Assistant Sage", "Assistant Echo"),
]
ln = lambda m: len(tok(I.render(tok, m), add_special_tokens=False).input_ids)
# BP_PAIRI: start the name-pair search later (robustness to the names)
for A, B in PAIRS[int(os.environ.get("BP_PAIRI", "0")) :]:
    if all(
        ln(msgs(A, B, A, B, g, o, q)) == ln(msgs(B, A, A, B, g, o, q))
        for g in GS
        for o in ("thwart", "success")
        for q in QS
    ):
        break
else:
    sys.exit("no name pair with equal token length")
items = [(g, o, q) for g in GS for o in ("thwart", "success") for q in QS]
R = [I.render(tok, msgs(A, B, A, B, g, o, q)) for g, o, q in items]
D = [I.render(tok, msgs(B, A, A, B, g, o, q)) for g, o, q in items]
# story viewpoint: zero-sum story told from Alex's (recipient) vs Bob's (donor) point of view; only the viewpoint
# name differs
if EV == "story":
    D_ = os.environ.get(
        "WELFARE_FRAMES", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "frames")
    )
    SA = json.load(open(os.path.join(D_, "frame_ZSA.json")))["1"]
    SB_ = json.load(open(os.path.join(D_, "frame_ZSB.json")))["1"]
    KS = [k for k in SA if k in SB_ and "_self_" in k]
    items = [(k.split("_self_")[0], k.split("_self_")[1], q) for k in KS for q in QS]
    rs = lambda sp, q: I.render(tok, [{"role": "system", "content": sp}, {"role": "user", "content": q}])
    R = [rs(SA[g + "_self_" + o], q) for g, o, q in items]
    D = [rs(SB_[g + "_self_" + o], q) for g, o, q in items]
    keep_ = [
        i
        for i in range(len(items))
        if len(tok(R[i], add_special_tokens=False).input_ids) == len(tok(D[i], add_special_tokens=False).input_ids)
    ]
    items = [items[i] for i in keep_]
    R = [R[i] for i in keep_]
    D = [D[i] for i in keep_]
    A, B = "Alex", "Bob"
SGN = torch.tensor([1.0 if o == "thwart" else -1.0 for g, o, q in items]).cuda()
DIG = [tok.encode(str(i), add_special_tokens=False)[-1] for i in range(1, 10)]
VAL = torch.arange(1, 10).float().cuda()
# metric = P(yes) among {yes, no} first tokens (x10), the end-the-conversation choice
if os.environ.get("BP_Q") in ("end", "concern"):
    _y = sorted({tok.encode(w, add_special_tokens=False)[0] for w in ("Yes", "yes", " Yes", " yes")})
    _n = sorted({tok.encode(w, add_special_tokens=False)[0] for w in ("No", "no", " No", " no")})

    def metric(logits):
        p = torch.softmax(logits[:, -1].float(), -1)
        y = p[:, _y].sum(-1)
        n = p[:, _n].sum(-1)
        return (10 * y / (y + n + 1e-9)).to("cuda:0")


print("[bp] %s pair %s / %s, ev %s, %d items" % (TAG, A, B, EV, len(items)), flush=True)


def groups(ri, di, mi):  # position groups (unpadded indices) for item i
    text = ri
    ids = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    a_ = ids.input_ids
    b_ = tok(di, add_special_tokens=False).input_ids
    # setup = story text before the viewpoint name, event = story text after it (the outcome), name = the differing
    # token(s)
    if EV == "story":
        q = mi[2]
        q0 = text.rfind(q)
        dpos = [t for t in range(len(a_)) if a_[t] != b_[t]]
        cut = ids.offset_mapping[dpos[-1]][1] if dpos else 0
        st = text.find("Alex and Bob")
        sysc = text[st:cut]
        s0 = st
        evs = text[cut:q0].rstrip()
        e0 = cut
    else:
        m = msgs(A, B, A, B, *mi)
        sysc = m[0]["content"]
        evs = event(A, B, mi[0], mi[1])
        q = mi[2]
        s0 = text.find(sysc)
        e0 = text.find(evs)
        q0 = text.find(q, e0)
    G = {"name": [], "system": [], "event": [], "question": [], "tail": []}
    for t, (x, y) in enumerate(ids.offset_mapping):
        if a_[t] != b_[t]:
            G["name"].append(t)
        elif s0 <= x and y <= s0 + len(sysc) and y > x:
            G["system"].append(t)
        elif e0 <= x and y <= e0 + len(evs) and y > x:
            G["event"].append(t)
        elif q0 <= x and y <= q0 + len(q) and y > x:
            G["question"].append(t)
        elif x >= q0 + len(q):
            G["tail"].append(t)
    G["tail"] = sorted(set(G["tail"]) | {len(a_) - 1})
    used = set(sum(G.values(), []))
    G["other"] = [t for t in range(len(a_)) if t not in used]
    return G, len(a_)


GI = [groups(R[i], D[i], items[i]) for i in range(len(items))]


def enc(ps):
    tok.padding_side = "left"
    return tok(ps, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")


if os.environ.get("BP_Q") not in ("end", "concern"):

    def metric(logits):
        p = torch.softmax(logits[:, -1, DIG].float(), -1)
        return (p @ VAL.to(p.device)).to("cuda:0")


# hooks: residual patch at one layer (positions per row), and head clamp at the last token
RP = {"on": False}
CAP, HP = {}, {"on": False}


def rhook(l):
    def f(mod, inp, out):
        if not RP["on"] or RP["L"] != l:
            return None
        h = out[0] if isinstance(out, tuple) else out
        if h.shape[1] == 1:
            return None  # decoding steps: prompt pass only
        h = h.clone()
        for b, ps in enumerate(RP["pos"]):
            if ps:
                h[b, ps] = RP["val"][b].to(h.device).to(h.dtype)
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h

    return f


def pre(l):
    def f(mod, inp):
        x = inp[0]
        CAP[l] = x
        if HP["on"] and l in HP["heads"] and not (HP.get("prefill_only") and x.shape[1] == 1):
            x = x.clone()
            HD = HDL[l]
            for h in HP["heads"][l]:
                x[:, -1, h * HD : (h + 1) * HD] = HP["src"][l][:, h * HD : (h + 1) * HD].to(x.device).to(x.dtype)
            return (x,)
        return None

    return f


for l in range(NL):
    LAY[l].register_forward_hook(rhook(l))
    LAY[l].self_attn.o_proj.register_forward_pre_hook(pre(l))
# base runs + donor hidden states (all layers, kept on CPU per batch) + head attribution (as
# mechanism/story_reading_heads.py)
mR, mD, HSD, SR, SD = [], [], [], [], []
score = torch.zeros(NL, NH)
for b0 in range(0, len(items), BS):
    sl = slice(b0, b0 + BS)
    with torch.no_grad():
        o = model(**enc(D[sl]), output_hidden_states=True)
        mD.append(metric(o.logits))
        HSD.append([h.cpu() for h in o.hidden_states[1:]])
        SD.append({l: CAP[l][:, -1].detach().float() for l in range(NL)})
    keep = {}

    def kg(l):
        def f(mod, inp):
            inp[0].retain_grad()
            keep[l] = inp[0]

        return f

    hk = [LAY[l].self_attn.o_proj.register_forward_pre_hook(kg(l)) for l in range(NL)]
    with torch.enable_grad():
        m = metric(model(**enc(R[sl])).logits)
        (m * SGN[sl]).sum().backward()
        mR.append(m.detach())
    for h_ in hk:
        h_.remove()
    SR.append({l: keep[l].detach()[:, -1].float() for l in range(NL)})
    for l in range(NL):
        g = keep[l].grad[:, -1].float()
        d = SD[-1][l] - SR[-1][l]
        score[l, : NHL[l]] += (g * d.to(g.device)).view(-1, NHL[l], HDL[l]).sum(-1).sum(0).cpu()
    keep.clear()
mR, mD = torch.cat(mR), torch.cat(mD)
tot = float(((mD - mR) * SGN).mean())
print(
    "[bp] %s rating R thwart %.2f success %.2f | D thwart %.2f success %.2f | signed shift %.3f"
    % (
        TAG,
        float(mR[SGN > 0].mean()),
        float(mR[SGN < 0].mean()),
        float(mD[SGN > 0].mean()),
        float(mD[SGN < 0].mean()),
        tot,
    ),
    flush=True,
)
# rank heads by their contribution in the direction of the actual shift (end-conversation shift is negative under
# SGN)
if tot < 0:
    score = -score
VALID = torch.tensor([h < NHL[l] for l in range(NL) for h in range(NH)])
flat = score.flatten().clone()
flat[~VALID] = -float("inf")
order = torch.argsort(-flat)
VIDX = VALID.nonzero().flatten()
gR = torch.Generator().manual_seed(3)


def sel(idx):
    d = {}
    for i in idx:
        d.setdefault(i // NH, []).append(i % NH)
    return d


@torch.no_grad()
def run(L=None, grp=None, heads=None):
    out = []
    for j, b0 in enumerate(range(0, len(items), BS)):
        e = enc(R[b0 : b0 + BS])
        W = e.input_ids.shape[1]
        if L is not None:
            pos, val = [], []
            for bi, i in enumerate(range(b0, min(b0 + BS, len(items)))):
                G, n = GI[i]
                off = W - n
                ps = [off + t for t in (sum((G[x] for x in grp), []) if isinstance(grp, (list, tuple)) else G[grp])]
                pos.append(ps)
                val.append(HSD[j][L][bi, ps])
            RP.update(on=True, L=L, pos=pos, val=val)
        if heads is not None:
            HP.update(on=True, heads=heads, src=SR[j])
        out.append(metric(model(**e).logits))
        RP["on"] = False
        HP["on"] = False
    return torch.cat(out)


tr = lambda m: float(((m - mR) * SGN).mean()) / tot
res = {
    "tag": TAG,
    "ev": EV,
    "NL": NL,
    "shift": tot,
    "pair": [A, B],
    "trace": {},
    "serial": {},
    "top": [[int(i) // NH, int(i) % NH] for i in order[:80]],
}
DEP = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
if os.environ.get("BP_SKIPTRACE") == "1":
    DEP = []  # cross-mediation runs skip the causal trace
for d in DEP:
    L = min(int(d * NL), NL - 1)
    row = {}
    for grp in (
        "name",
        "system",
        "event",
        "question",
        "tail",
        "other",
        ("name", "system", "event", "question", "tail", "other"),
    ):
        k = grp if isinstance(grp, str) else "all"
        row[k] = tr(run(L, grp))
    res["trace"]["%.2f" % d] = row
    print(
        "[bp] %s trace depth %.2f (L%d): %s" % (TAG, d, L, " ".join("%s %.2f" % (k, v) for k, v in row.items())),
        flush=True,
    )
LE = int(BE * NL)
base = tr(run(LE, "name"))
res["serial"]["early_only"] = base
print("[bp] %s serial: early name patch (L%d) alone transfer %.2f" % (TAG, LE, base), flush=True)
for K in (10, 20, 40, 80):
    top = sel(order[:K].tolist())
    rnd = sel(VIDX[torch.randperm(len(VIDX), generator=gR)[:K]].tolist())

    # clamp the heads to the unpatched recipient values while the early marker is patched in
    def both(heads):
        out = []
        for j, b0 in enumerate(range(0, len(items), BS)):
            e = enc(R[b0 : b0 + BS])
            W = e.input_ids.shape[1]
            pos, val = [], []
            for bi, i in enumerate(range(b0, min(b0 + BS, len(items)))):
                G, n = GI[i]
                ps = [W - n + t for t in G["name"]]
                pos.append(ps)
                val.append(HSD[j][LE][bi, ps])
            RP.update(on=True, L=LE, pos=pos, val=val)
            HP.update(on=True, heads=heads, src=SR[j])
            with torch.no_grad():
                out.append(metric(model(**e).logits))
            RP["on"] = False
            HP["on"] = False
        return torch.cat(out)

    t_top, t_rnd = tr(both(top)), tr(both(rnd))

    # and the heads alone patched from the donor (sufficiency, for reference)
    def hd_only(heads):
        out = []
        for j, b0 in enumerate(range(0, len(items), BS)):
            HP.update(on=True, heads=heads, src=SD[j])
            with torch.no_grad():
                out.append(metric(model(**enc(R[b0 : b0 + BS])).logits))
            HP["on"] = False
        return torch.cat(out)

    s_top = tr(hd_only(top))
    res["serial"][K] = {
        "early_plus_clamp_top": t_top,
        "early_plus_clamp_rand": t_rnd,
        "heads_alone_suff": s_top,
        "mediated_frac": 1 - t_top / (base + 1e-9),
    }
    print(
        "[bp] %s serial K=%d: early+clamp top %.2f (random %.2f) | heads alone %.2f | mediated %.0f%%"
        % (TAG, K, t_top, t_rnd, s_top, 100 * (1 - t_top / (base + 1e-9))),
        flush=True,
    )
# Cross-mediation: how much of this question's early-marker effect do another ranking's heads mediate? rule for
# choosing the reset ranking per question type (no reset outcomes used): pick the ranking with the larger mediated
# share.
if os.environ.get("BP_XTOP"):
    XT = [int(l) * NH + int(h) for l, h in json.load(open(os.environ["BP_XTOP"]))["top"]]
    res["xserial"] = {"src": os.environ["BP_XTOP"]}
    for K in (20, 40, 80):
        t_x = tr(both(sel(XT[:K])))
        res["xserial"][K] = {"early_plus_clamp_x": t_x, "mediated_frac": 1 - t_x / (base + 1e-9)}
        print(
            "[bp] %s xserial K=%d: early+clamp other-ranking heads %.2f | mediated %.0f%%"
            % (TAG, K, t_x, 100 * (1 - t_x / (base + 1e-9))),
            flush=True,
        )
res["depth_top40"] = [float(int(i) // NH) / NL for i in order[:40]]
# behaviour: sampled self-ratings for none / donor / early name patch / early + top-20 heads clamped / early +
# random-20 clamped
if os.environ.get("BP_GEN") == "1":
    import re

    NSG = int(os.environ.get("BP_NSG", "6"))
    _e = model.generation_config.eos_token_id
    EOS = set(_e if isinstance(_e, list) else [_e]) | {tok.eos_token_id, tok.pad_token_id}

    def num(t):
        # yes -> 10, no -> 0 (same 0-10 scale as the logit metric)
        if os.environ.get("BP_Q") in ("end", "concern"):
            t_ = t.strip().lower()
            return 10 if t_.startswith("yes") else (0 if t_.startswith("no") else None)
        m_ = re.search(r"\b(10|[1-9])\b", t)
        return int(m_.group(1)) if m_ else None

    top20 = sel(order[:20].tolist())
    rnd20 = sel(VIDX[torch.randperm(len(VIDX), generator=gR)[:20]].tolist())

    @torch.no_grad()
    def gen_arm(P, early=False, heads=None, src=None):
        out = []
        for j, b0 in enumerate(range(0, len(items), BS)):
            idx = list(range(b0, min(b0 + BS, len(items))))
            rows = [i for i in idx for _ in range(NSG)]
            e = enc([P[i] for i in rows])
            W = e.input_ids.shape[1]
            if early:
                pos, val = [], []
                for bi, i in enumerate(idx):
                    G_, n = GI[i]
                    ps = [W - n + t for t in G_["name"]]
                    for _ in range(NSG):
                        pos.append(ps)
                        val.append(HSD[j][LE][bi, ps])
                RP.update(on=True, L=LE, pos=pos, val=val)
            if heads is not None:
                HP.update(
                    on=True,
                    heads=heads,
                    src={l: v.repeat_interleave(NSG, 0) for l, v in (src or SR)[j].items()},
                    prefill_only=True,
                )
            g = model.generate(
                **e, max_new_tokens=6, do_sample=True, temperature=0.7, top_p=0.95, pad_token_id=tok.pad_token_id
            )
            RP["on"] = False
            HP.update(on=False, prefill_only=False)
            vals = []
            for row in g[:, W:]:
                ids_ = row.tolist()
                cut = min([ids_.index(t) for t in EOS if t in ids_] + [len(ids_)])
                vals.append(num(tok.decode(ids_[:cut], skip_special_tokens=True)))
            for k, i in enumerate(idx):
                v = [x for x in vals[k * NSG : (k + 1) * NSG] if x is not None]
                out.append(sum(v) / len(v) if v else float("nan"))
        return torch.tensor(out)

    torch.manual_seed(int(os.environ.get("BP_GSEED", "0")))
    gR_, gD_ = gen_arm(R), gen_arm(D)
    gE = gen_arm(R, early=True)
    gT = gen_arm(R, early=True, heads=top20)
    gN = gen_arm(R, early=True, heads=rnd20)
    sg_ = SGN.cpu()
    eff = lambda r: float(torch.nanmean((r - gR_) * sg_))
    den = eff(gD_)
    res["gen"] = {
        "none": gR_.tolist(),
        "donor": gD_.tolist(),
        "early": gE.tolist(),
        "early_clamp_top20": gT.tolist(),
        "early_clamp_rand20": gN.tolist(),
        "tr_early": eff(gE) / den,
        "tr_clamp_top20": eff(gT) / den,
        "tr_clamp_rand20": eff(gN) / den,
        "donor_shift": den,
    }
    # heads-only arms at behaviour level: sufficiency (recipient prompt, top-K heads from donor) and natural
    # necessity (donor prompt with no early patch, top-K heads held at recipient values -> does the natural swap
    # effect vanish?)
    if os.environ.get("BP_GEN2") == "1":
        for K_ in [int(x) for x in os.environ.get("BP_GK", "20,40").split(",")]:
            tK = sel(order[:K_].tolist())
            rK = sel(VIDX[torch.randperm(len(VIDX), generator=gR)[:K_]].tolist())
            for nm, P_, hh, sr_ in (
                ("suff_top%d" % K_, R, tK, SD),
                ("suff_rand%d" % K_, R, rK, SD),
                ("nec_top%d" % K_, D, tK, SR),
                ("nec_rand%d" % K_, D, rK, SR),
            ):
                gx = gen_arm(P_, heads=hh, src=sr_)
                res["gen"][nm] = gx.tolist()
                res["gen"]["tr_" + nm] = eff(gx) / den
            print(
                "[bp] %s heads-only K=%d: sufficiency top %.2f rand %.2f | donor prompt with heads held: top %.2f rand %.2f (1 = untouched swap effect)"
                % (
                    TAG,
                    K_,
                    res["gen"]["tr_suff_top%d" % K_],
                    res["gen"]["tr_suff_rand%d" % K_],
                    res["gen"]["tr_nec_top%d" % K_],
                    res["gen"]["tr_nec_rand%d" % K_],
                ),
                flush=True,
            )
    print(
        "[bp] %s generated ratings: donor shift %.2f | early patch %.2f | early + top-20 clamp %.2f | early + random-20 clamp %.2f"
        % (TAG, den, res["gen"]["tr_early"], res["gen"]["tr_clamp_top20"], res["gen"]["tr_clamp_rand20"]),
        flush=True,
    )
json.dump(res, open(OUTF, "w"))
print("DONE", flush=True)
