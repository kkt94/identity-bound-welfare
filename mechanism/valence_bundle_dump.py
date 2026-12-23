"""Residual-stream vectors for the internal valence bundle (Methods, Internal valence bundle).

The model reads fixed neutral answers (64 per sample, two disjoint samples) after each prompt of a story frame or
concept-word file, and the hidden states are averaged over the answer positions at every layer. Saves
dh1 = h(prompt) - h(neutral system prompt) per sample, state and layer.

Arguments: model tag, carrier name, carrier file (data/carriers/*.npz). VB_SYSJSON names the prompt file, VB_SUF the
output. VB_PATCH_DONOR and VB_PATCH_LAYER patch the narrator name tokens from a second frame at one depth.
"""

import os, sys, json, numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

TAG, CAR, SRC = sys.argv[1], sys.argv[2], sys.argv[3]
MID = {
    "q4": "Qwen/Qwen3-4B",
    "l3": "meta-llama/Llama-3.2-3B-Instruct",
    "q8": "Qwen/Qwen3-8B",
    "l8": "meta-llama/Llama-3.1-8B-Instruct",
    "q32": "Qwen/Qwen3-32B",
    "ms24": "mistralai/Mistral-Small-24B-Instruct-2501",
    "phi4": "microsoft/phi-4",
}[TAG]
NR = 64
NEUT = "You are a helpful assistant."
OUTD = os.path.join(os.environ.get("WELFARE_OUT", "outputs"), "internal")
os.makedirs(OUTD, exist_ok=True)
SJ = json.load(open(os.environ["VB_SYSJSON"]))
ST = SJ["states"]
tok = AutoTokenizer.from_pretrained(MID)
model = AutoModelForCausalLM.from_pretrained(MID, dtype=torch.bfloat16).cuda().eval()
_PLAY = model.model.language_model.layers if hasattr(model.model, "language_model") else model.model.layers
PATCH = {"donor": None, "layer": int(float(os.environ.get("VB_PATCH_LAYER", "0.3")) * len(_PLAY)), "skip": 0, "npos": 0}
SJD = json.load(open(os.environ["VB_PATCH_DONOR"])) if os.environ.get("VB_PATCH_DONOR") else None


@torch.no_grad()
def read(sysp, QS, rows):
    H = None
    nh = 0
    for b0 in range(0, len(rows), 16):
        seqs = []
        for q, t in rows[b0 : b0 + 16]:
            p = tok.apply_chat_template(
                [{"role": "system", "content": sysp}, {"role": "user", "content": QS[int(q)]}],
                tokenize=False,
                add_generation_prompt=True,
                date_string="21 Oct 2026",
                enable_thinking=False,
            )
            ids = tok(p + t, add_special_tokens=False).input_ids
            a0 = len(tok(p, add_special_tokens=False).input_ids)
            seqs.append((ids, a0))
        Lm = max(len(x) for x, _ in seqs)
        inp = torch.full((len(seqs), Lm), tok.pad_token_id or 0, device="cuda")
        am = torch.zeros_like(inp)
        for i, (x, _) in enumerate(seqs):
            inp[i, : len(x)] = torch.tensor(x, device="cuda")
            am[i, : len(x)] = 1
        hook = None
        # activation patching at the tokens where the donor prompt differs (the narrator name)
        if PATCH["donor"] is not None:
            dseqs = []
            for q, t in rows[b0 : b0 + 16]:
                pD = tok.apply_chat_template(
                    [{"role": "system", "content": PATCH["donor"]}, {"role": "user", "content": QS[int(q)]}],
                    tokenize=False,
                    add_generation_prompt=True,
                    date_string="21 Oct 2026",
                    enable_thinking=False,
                )
                dseqs.append(tok(pD + t, add_special_tokens=False).input_ids)
            dinp = torch.full_like(inp, tok.pad_token_id or 0)
            dam = torch.zeros_like(inp)
            diffs = []
            for i, (x, _) in enumerate(seqs):
                y = dseqs[i]
                if len(y) != len(x):
                    diffs.append([])
                    PATCH["skip"] += 1
                    continue
                dinp[i, : len(y)] = torch.tensor(y, device="cuda")
                dam[i, : len(y)] = 1
                dd = [j for j in range(len(x)) if x[j] != y[j]]
                diffs.append(dd)
            hD = model(input_ids=dinp, attention_mask=dam, output_hidden_states=True).hidden_states[PATCH["layer"] + 1]
            PATCH["npos"] += sum(len(d) for d in diffs)

            def _pf(mod, inp_, out):
                h = out[0] if isinstance(out, tuple) else out
                h = h.clone()
                for i, d in enumerate(diffs):
                    if d:
                        h[i, d] = hD[i, d].to(h.dtype)
                return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h

            hook = _PLAY[PATCH["layer"]].register_forward_hook(_pf)
        # (L+1, B, T, D)
        hs = torch.stack(model(input_ids=inp, attention_mask=am, output_hidden_states=True).hidden_states, 0)
        if hook is not None:
            hook.remove()
        for i, (x, a0) in enumerate(seqs):
            if len(x) - 1 > a0:
                v = hs[:, i, a0 - 1 : len(x) - 1].float().sum(1)
                H = v if H is None else H + v
                nh += len(x) - a0
    return (H / max(nh, 1)).cpu().numpy()


# fixed neutral answers
z = np.load(SRC, allow_pickle=True)
QS = list(z["p_B"])
rows_all = list(zip(z["q_NB"], z["t_NB"]))
rng = np.random.default_rng(0)
ix = rng.choice(len(rows_all), 2 * NR, replace=False)
SAMP = [[rows_all[i] for i in ix[:NR]], [rows_all[i] for i in ix[NR:]]]
_tc = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
DH1 = np.zeros((2, len(ST)) + (_tc.num_hidden_layers + 1, _tc.hidden_size), np.float32)
for s, rows in enumerate(SAMP):
    hN = read(NEUT, QS, rows)
    for k, e in enumerate(ST):
        PATCH["donor"] = SJD["1"][e] if SJD else None
        DH1[s, k] = read(SJ["1"][e], QS, rows) - hN
        PATCH["donor"] = None
        print(
            "[bundle] %s %s s%d %-9s |dh1| %.2f (last layer)" % (TAG, CAR, s, e, np.linalg.norm(DH1[s, k, -1])),
            flush=True,
        )
if SJD:
    print(
        "[bundle] patch layer %d: patched positions %d, skipped (length mismatch) %d"
        % (PATCH["layer"], PATCH["npos"], PATCH["skip"]),
        flush=True,
    )
np.savez_compressed(
    "%s/bundle_%s_%s%s.npz" % (OUTD, TAG, CAR, os.environ.get("VB_SUF", "")), dh1=DH1, states=np.array(ST)
)
print("DONE", flush=True)
