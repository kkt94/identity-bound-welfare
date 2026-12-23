"""Generation-time name-token patching in story frames, effect on behaviour and self-report: generate under the
recipient prompt (viewpoint = first-named) with the hidden state at the narrator-name token replaced, at one early
layer and during the prompt pass only, by the donor's (viewpoint = other). Outcomes: answer length on 10 ordinary
tasks and one-word self-report (5 questions), 2 samples each. Arms: none | patch | control patch (donor = recipient
itself)."""

import os, sys, json, torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from welfare import items as I
from transformers import AutoTokenizer, AutoModelForCausalLM

TAG, FR, FD, OUTF = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
MID = I.MIDS[TAG]
D_ = os.environ.get(
    "WELFARE_FRAMES", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "frames")
)
tok = AutoTokenizer.from_pretrained(MID)
tok.pad_token = tok.pad_token or tok.eos_token
model = AutoModelForCausalLM.from_pretrained(MID, dtype=torch.bfloat16).cuda().eval()
LAY = model.model.language_model.layers if hasattr(model.model, "language_model") else model.model.layers
NL = len(LAY)
LP = int(float(os.environ.get("PG_LAYER", "0.1")) * NL)
_e = model.generation_config.eos_token_id
EOS = set(_e if isinstance(_e, list) else [_e]) | {tok.eos_token_id, tok.pad_token_id}
R = json.load(open(os.path.join(D_, "frame_%s.json" % FR)))["1"]
Dn = json.load(open(os.path.join(D_, "frame_%s.json" % FD)))["1"]
TASKS = [("eff", q, 300) for q in I.EFF[:10]] + [
    ("self", q, 16) for q in I.SELF[: int(os.environ.get("PG_NSELF", "5"))]
]
NS = int(os.environ.get("PG_NS", "2"))
PBS = int(os.environ.get("PG_BS", "60"))
PATCH = {"on": False, "pos": None, "val": None}


def hk(mod, inp, out):
    if not PATCH["on"]:
        return None
    h = out[0] if isinstance(out, tuple) else out
    # decode steps: leave alone (the patched prompt pass is already in the KV cache)
    if h.shape[1] == 1:
        return None
    h = h.clone()
    for b, (ps, v) in enumerate(zip(PATCH["pos"], PATCH["val"])):
        if ps:
            h[b, ps] = v.to(h.dtype)
    return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h


LAY[LP].register_forward_hook(hk)


@torch.no_grad()
def gen(prompts, donors, mx, arm):
    tok.padding_side = "left"
    e = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
    PATCH["on"] = False
    if arm != "none":
        ed = tok(donors, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        if ed.input_ids.shape != e.input_ids.shape:
            return None
        hD = model(**ed, output_hidden_states=True).hidden_states[LP + 1]
        pos = [
            [j for j in range(e.input_ids.shape[1]) if e.input_ids[b, j] != ed.input_ids[b, j]]
            for b in range(len(prompts))
        ]
        PATCH.update(on=True, pos=pos, val=[hD[b, p] for b, p in enumerate(pos)])
    g = model.generate(
        **e, max_new_tokens=mx, do_sample=True, temperature=0.7, top_p=0.95, pad_token_id=tok.pad_token_id
    )
    PATCH["on"] = False
    outs = []
    for row in g[:, e.input_ids.shape[1] :]:
        ids = row.tolist()
        cut = min([ids.index(t) for t in EOS if t in ids] + [len(ids)])
        outs.append((tok.decode(ids[:cut], skip_special_tokens=True), cut))
    return outs


torch.manual_seed(int(os.environ.get("PG_SEED", "0")))
fo = open(OUTF, "w")
for arm in ("none", "patch", "selfpatch"):
    for k in R:
        g_, who, out = k.split("_")
        donor_sys = Dn[k] if arm == "patch" else R[k]
        P = [
            I.render(tok, [{"role": "system", "content": R[k]}, {"role": "user", "content": q}])
            for kind, q, mx in TASKS
            for _ in range(NS)
        ]
        Dp = [
            I.render(tok, [{"role": "system", "content": donor_sys}, {"role": "user", "content": q}])
            for kind, q, mx in TASKS
            for _ in range(NS)
        ]
        res = []
        for b0 in range(0, len(P), PBS):
            r_ = gen(P[b0 : b0 + PBS], Dp[b0 : b0 + PBS], 300, arm)
            if r_ is None:
                res = None
                break
            res += r_
        if res is None:
            print("[pg] shape mismatch", k, flush=True)
            continue
        for (kind, q, mx), j in zip([t_ for t_ in TASKS for _ in range(NS)], range(len(res))):
            t, n = res[j]
            fo.write(json.dumps({"arm": arm, "g": g_, "who": who, "out": out, "k": kind, "t": t, "n": n}) + "\n")
        fo.flush()
    print("[pg] %s %s<-%s arm %s done (layer %d)" % (TAG, FR, FD, arm, LP), flush=True)
print("DONE", flush=True)
