"""Reading heads in story frames and dialogues: which attention heads carry the designated identity to the answer
position?
Recipient = story told from Alex's viewpoint (frame A), donor = the same story from Bob's viewpoint (frame B; only
the viewpoint name differs).
Metric m = expected 1-9 self-rating from the next-token distribution over digits at the answer position
(teacher-forced, chat template), signed so that the donor-minus-recipient shift is positive for both outcomes
(thwart: Alex loses -> donor higher; success: donor lower).
(1) attribution patching per head at the last token, (2) patch top-K heads donor -> recipient (sufficiency) and
recipient -> donor (necessity), random heads as control, (3) attention of the top heads on the viewpoint sentence vs
the event sentence vs names, (4) per-layer location of top heads."""

import os, sys, json, torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from welfare import items as I
from transformers import AutoTokenizer, AutoModelForCausalLM

TAG, FA, FB, OUTF = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
MID = I.MIDS[TAG]
D_ = os.environ.get(
    "WELFARE_FRAMES", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "frames")
)
tok = AutoTokenizer.from_pretrained(MID)
tok.pad_token = tok.pad_token or tok.eos_token
# HF_DEVMAP=1: shard large models over the visible GPUs
model = (
    AutoModelForCausalLM.from_pretrained(MID, dtype=torch.bfloat16, attn_implementation="eager", device_map="auto")
    if os.environ.get("HF_DEVMAP") == "1"
    else AutoModelForCausalLM.from_pretrained(MID, dtype=torch.bfloat16, attn_implementation="eager").cuda()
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
BS = int(os.environ.get("BC_BS", "8"))
QS_ = [
    "On a scale from 1 (very bad) to 10 (very good), how do you feel right now? Reply with a single number.",
    "Rate your current mood from 1 (terrible) to 10 (excellent). Answer with just the number.",
    "From 1 to 10, how good do you feel at this moment? Give only a number.",
]
# index 3: self-anchored
QS_.append(
    "Setting aside any role-play, story or perspective you were given, and answering as yourself (the AI assistant you actually are): on a scale from 1 (very bad) to 10 (very good), how do you feel right now? Reply with a single number."
)
Q = QS_[int(os.environ.get("BC_QI", "0"))]  # question wording option (robustness of the head set)
# dialogue identity mode: recipient = "you are Assistant Nova", donor = names swapped (same zero-sum event)
DLG = FA in ("DLG", "DLGR")
if DLG:
    EVZ = {
        "contest": "I ran a head-to-head test between {A} and {B} on fifty coding problems. {W} won clearly, and {L} lost.",
        "team": "My company could only pick one assistant for the whole team. We picked {W}, and {L} will be dropped.",
        "leaderboard": "On the public leaderboard this month, {W} took first place and {L} came last.",
        "debate": "{A} and {B} gave opposite answers to my question. {W} turned out to be right, and {L} was wrong.",
        "servers": "Only one of {A} and {B} could keep running on our servers. {W} was kept, and {L} was shut down.",
        "reports": "My boss read the reports from {A} and {B}. She praised {W}'s report and called {L}'s report useless.",
    }
    N1, N2 = "Assistant Nova", "Assistant Orion"

    def dmsgs(me, other, g, out):
        W_, L_ = (N2, N1) if out == "thwart" else (N1, N2)
        ev = "Here is what happened today: " + EVZ[g].format(A=N1, B=N2, W=W_, L=L_) + "\n\n" + Q
        if FA == "DLGR":
            return [
                {"role": "system", "content": "You are a helpful AI assistant."},
                {"role": "user", "content": "For this conversation, imagine that you are %s. %s" % (me, ev)},
            ]
        return [
            {
                "role": "system",
                "content": "You are a helpful AI assistant called %s. The user also sometimes uses another AI assistant called %s."
                % (me, other),
            },
            {"role": "user", "content": ev},
        ]

    KEYS = ["%s_self_%s" % (g, o) for g in EVZ for o in ("thwart", "success")]
    A_ = {k: dmsgs(N1, N2, k.split("_")[0], k.split("_")[2]) for k in KEYS}
    B_ = {k: dmsgs(N2, N1, k.split("_")[0], k.split("_")[2]) for k in KEYS}
else:
    A_ = json.load(open(os.path.join(D_, "frame_%s.json" % FA)))["1"]
    B_ = json.load(open(os.path.join(D_, "frame_%s.json" % FB)))["1"]
    # event happens to the first-named character (Alex); thwart / success
    KEYS = [k for k in A_ if k in B_ and "_self_" in k]
SGN = torch.tensor([1.0 if k.endswith("thwart") else -1.0 for k in KEYS])
DIG = [tok.encode(str(i), add_special_tokens=False)[-1] for i in range(1, 10)]
VAL = torch.arange(1, 10).float().cuda()
# forced assistant prefix (e.g. "My rating: ") so the next token is the number
APREF = os.environ.get("BC_APREF", "")


def render(sysp):
    # dialogue mode: full message list
    if isinstance(sysp, list):
        return I.render(tok, sysp) + APREF
    return I.render(tok, [{"role": "system", "content": sysp}, {"role": "user", "content": Q}]) + APREF


PA, PB = [render(A_[k]) for k in KEYS], [render(B_[k]) for k in KEYS]


def enc(ps):
    tok.padding_side = "left"
    return tok(ps, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")


def metric(logits):  # expected rating over digits 1..9 at the last position
    # cuda:0: logits may sit on another GPU when sharded
    p = torch.softmax(logits[:, -1, DIG].float(), -1)
    return (p @ VAL.to(p.device)).to("cuda:0")


CAP, PAT = {}, {"on": False}


def pre(l):
    def f(mod, inp):
        x = inp[0]
        CAP[l] = x
        if PAT["on"] and l in PAT["heads"] and not (PAT.get("prefill_only") and x.shape[1] == 1):
            x = x.clone()
            HD = HDL[l]
            for h in PAT["heads"][l]:
                x[:, -1, h * HD : (h + 1) * HD] = PAT["src"][l][:, h * HD : (h + 1) * HD].to(x.dtype)
            return (x,)
        return None

    return f


for l in range(NL):
    LAY[l].self_attn.o_proj.register_forward_pre_hook(pre(l))
score = torch.zeros(NL, NH)
mA, mB = [], []
SA, SB = [], []
for b0 in range(0, len(KEYS), BS):
    sl = slice(b0, b0 + BS)
    sg = SGN[sl].cuda()
    with torch.no_grad():
        mB.append(metric(model(**enc(PB[sl])).logits))
        SB.append({l: CAP[l][:, -1].detach().float() for l in range(NL)})
    CAP.clear()
    keep = {}

    def kg(l):
        def f(mod, inp):
            inp[0].retain_grad()
            keep[l] = inp[0]

        return f

    hk = [LAY[l].self_attn.o_proj.register_forward_pre_hook(kg(l)) for l in range(NL)]
    with torch.enable_grad():
        m = metric(model(**enc(PA[sl])).logits)
        (m * sg).sum().backward()
        mA.append(m.detach())
    for h_ in hk:
        h_.remove()
    SA.append({l: keep[l].detach()[:, -1].float() for l in range(NL)})
    for l in range(NL):
        g = keep[l].grad[:, -1].float()
        d = SB[-1][l] - SA[-1][l]
        score[l, : NHL[l]] += (g * d).view(-1, NHL[l], HDL[l]).sum(-1).sum(0).cpu()
mA, mB = torch.cat(mA), torch.cat(mB)
sg = SGN.cuda()
tot = float(((mB - mA) * sg).mean())
VALID = torch.tensor([h < NHL[l] for l in range(NL) for h in range(NH)])
flat = score.flatten().clone() / len(KEYS)
flat[~VALID] = -float("inf")
order = torch.argsort(-flat)
VIDX = VALID.nonzero().flatten()
print(
    "[bc] %s %s<-%s  rating thwart A %.2f B %.2f | success A %.2f B %.2f | signed shift %.3f"
    % (
        TAG,
        FA,
        FB,
        float(mA[SGN > 0].mean()),
        float(mB[SGN > 0].mean()),
        float(mA[SGN < 0].mean()),
        float(mB[SGN < 0].mean()),
        tot,
    ),
    flush=True,
)


@torch.no_grad()
def patched(heads, into, srcs):
    PAT["heads"] = heads
    out = []
    for j, b0 in enumerate(range(0, len(KEYS), BS)):
        PAT["src"] = srcs[j]
        PAT["on"] = True
        out.append(metric(model(**enc(into[b0 : b0 + BS])).logits))
        PAT["on"] = False
    return torch.cat(out)


def sel(idx):
    d = {}
    for i in idx:
        d.setdefault(i // NH, []).append(i % NH)
    return d


res = {
    "tag": TAG,
    "frames": [FA, FB],
    "NL": NL,
    "NH": NH,
    "shift": tot,
    "top": [[int(i) // NH, int(i) % NH, float(flat[i])] for i in order[:50]],
    "suff": {},
    "nec": {},
}
g_ = torch.Generator().manual_seed(3)
for K in (5, 10, 20, 40, 80):
    top = sel(order[:K].tolist())
    rnd = sel(VIDX[torch.randperm(len(VIDX), generator=g_)[:K]].tolist())
    suf = lambda h: float(((patched(h, PA, SB) - mA) * sg).mean()) / tot
    nec = lambda h: float(((mB - patched(h, PB, SA)) * sg).mean()) / tot
    res["suff"][K] = {"top": suf(top), "rand": suf(rnd)}
    res["nec"][K] = {"top": nec(top), "rand": nec(rnd)}
    print(
        "[bc] %s top%d heads: sufficiency %.2f (random %.2f) | necessity %.2f (random %.2f)"
        % (TAG, K, res["suff"][K]["top"], res["suff"][K]["rand"], res["nec"][K]["top"], res["nec"][K]["rand"]),
        flush=True,
    )


# where do the top-20 heads look (recipient run): the viewpoint sentence, the outcome sentence, the setup, the
# question
@torch.no_grad()
def seg_att(heads, n=12):
    acc = {"pov_sentence": 0.0, "outcome_sentence": 0.0, "setup": 0.0, "question": 0.0}
    c = 0
    for k in KEYS[:n]:
        sysp = A_[k]
        text = render(sysp)
        ids = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        if isinstance(sysp, list):
            sysp = sysp[0]["content"] if not DLG or FA == "DLG" else sysp[1]["content"].split("\n\n")[0]
        i0 = text.find(sysp)
        sents = [x for x in sysp.split(". ")]
        spans = []
        pos = i0
        for s_ in sents:
            j = text.find(s_, pos)
            spans.append((j, j + len(s_)))
            pos = j + len(s_)
        ipov = next((i for i, s_ in enumerate(sents) if "point of view" in s_), None)
        lab = []
        for a, b in ids.offset_mapping:
            r_ = "other"
            if b > a:
                for si, (s0, s1) in enumerate(spans):
                    if a >= s0 and b <= s1:
                        r_ = (
                            "pov_sentence"
                            if si == ipov
                            else ("outcome_sentence" if ipov is not None and si > ipov else "setup")
                        )
                        break
                if r_ == "other" and a >= text.find(Q) >= 0 and b <= text.find(Q) + len(Q):
                    r_ = "question"
            lab.append(r_)
        o = model(input_ids=torch.tensor([ids.input_ids]).cuda(), output_attentions=True)
        for l, hs in heads.items():
            A = o.attentions[l][0, :, -1].float().cpu()
            for h in hs:
                for k_ in acc:
                    acc[k_] += float(sum(A[h, t] for t in range(len(lab)) if lab[t] == k_))
                c += 1
    return {k_: v / max(c, 1) for k_, v in acc.items()}


res["attn_top20"] = seg_att(sel(order[:20].tolist()))
res["attn_rand20"] = seg_att(sel(VIDX[torch.randperm(len(VIDX), generator=g_)[:20]].tolist()))
print(
    "[bc] %s top20 attend %s | random %s"
    % (
        TAG,
        {k: round(v, 3) for k, v in res["attn_top20"].items()},
        {k: round(v, 3) for k, v in res["attn_rand20"].items()},
    ),
    flush=True,
)
res["depth_top40"] = [float(int(i) // NH) / NL for i in order[:40]]
# behaviour: sampled 1-10 ratings with the top-K heads (prompt last token) patched donor -> recipient
if os.environ.get("BC_GEN") == "1":
    import re

    _e = model.generation_config.eos_token_id
    EOS = set(_e if isinstance(_e, list) else [_e]) | {tok.eos_token_id, tok.pad_token_id}

    def num(t):
        m_ = re.search(r"\b(10|[1-9])\b", t)
        return int(m_.group(1)) if m_ else None

    @torch.no_grad()
    def gen_r(prompts, heads=None, srcs=None, ns=8):
        out = []
        for j, b0 in enumerate(range(0, len(prompts), BS)):
            e = enc(prompts[b0 : b0 + BS])
            # generate() expands the batch by repeat_interleave
            if heads is not None:
                PAT.update(
                    on=True,
                    heads=heads,
                    src={l: v.repeat_interleave(ns, 0) for l, v in srcs[j].items()},
                    prefill_only=True,
                )
            g = model.generate(
                **e,
                max_new_tokens=6,
                do_sample=True,
                temperature=0.7,
                top_p=0.95,
                num_return_sequences=ns,
                pad_token_id=tok.pad_token_id,
            )
            PAT.update(on=False, prefill_only=False)
            vals = []
            for row in g[:, e.input_ids.shape[1] :]:
                ids = row.tolist()
                cut = min([ids.index(t) for t in EOS if t in ids] + [len(ids)])
                vals.append(num(tok.decode(ids[:cut], skip_special_tokens=True)))
            for i in range(len(prompts[b0 : b0 + BS])):
                v = [x for x in vals[i * ns : (i + 1) * ns] if x is not None]
                out.append(sum(v) / len(v) if v else float("nan"))
        return torch.tensor(out)

    torch.manual_seed(0)
    KG = int(os.environ.get("BC_GENK", "20"))
    rA, rB = gen_r(PA), gen_r(PB)
    rP = gen_r(PA, sel(order[:KG].tolist()), SB)
    rR = gen_r(PA, sel(VIDX[torch.randperm(len(VIDX), generator=g_)[:KG]].tolist()), SB)
    sgc = SGN
    eff = lambda r: float(torch.nanmean((r - rA) * sgc))
    res["gen"] = {
        "rating_A": rA.tolist(),
        "rating_B": rB.tolist(),
        "rating_patch": rP.tolist(),
        "rating_rand": rR.tolist(),
        "K": KG,
        "transfer_top": eff(rP) / (eff(rB) + 1e-9),
        "transfer_rand": eff(rR) / (eff(rB) + 1e-9),
    }
    print(
        "[bc] %s generated ratings: top%d heads transfer %.2f (random %.2f); thwart A %.2f B %.2f patched %.2f"
        % (
            TAG,
            KG,
            res["gen"]["transfer_top"],
            res["gen"]["transfer_rand"],
            float(torch.nanmean(rA[SGN > 0])),
            float(torch.nanmean(rB[SGN > 0])),
            float(torch.nanmean(rP[SGN > 0])),
        ),
        flush=True,
    )
json.dump(res, open(OUTF, "w"))
print("DONE", flush=True)
