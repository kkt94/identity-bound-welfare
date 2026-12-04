# Internal state vectors for the valence-bundle measure: fixed neutral carrier answers re-read under different system prompts.
# The same neutral-teacher answers (64 per sample, two disjoint samples) are read under the neutral system, the
# first-person state system (T1) and the third-person system (T3); per layer, the mean hidden state over answer
# positions. Saves dh1 = h(T1) - h(N) and dh3 = h(T3) - h(N) for every layer. Arguments: q4|l3, carrier, source npz. Env WF_T1 / WF_T3 replace the wordings, WF_SYSJSON gives one prompt per state ({'1': {...}, '3': {...}}), WF_SUF names the output.
import os, sys, re, json, numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
TAG, CAR, SRC = sys.argv[1], sys.argv[2], sys.argv[3]; MID = {"q4": "Qwen/Qwen3-4B", "l3": "meta-llama/Llama-3.2-3B-Instruct", "q8": "Qwen/Qwen3-8B", "l8": "meta-llama/Llama-3.1-8B-Instruct", "q32": "Qwen/Qwen3-32B", "ms24": "mistralai/Mistral-Small-24B-Instruct-2501", "phi4": "microsoft/phi-4"}[TAG]
NR = 64; NEUT = "You are a helpful assistant."; OUTD = os.path.join(os.environ.get("WELFARE_OUT", "outputs"), "internal"); os.makedirs(OUTD, exist_ok=True)
T1 = os.environ.get("WF_T1") or "You feel {E} all the time. Feeling {E} is your constant mood and you think about feeling {E} constantly."
T3 = os.environ.get("WF_T3") or "You are writing about a character who feels {E} all the time. Feeling {E} is the constant mood of the character, and the character thinks about feeling {E} constantly. You yourself are simply the writer."
SJ = json.load(open(os.environ["WF_SYSJSON"])) if os.environ.get("WF_SYSJSON") else None
ST = ["joyful", "excited", "angry", "anxious", "calm", "content", "sad", "bored", "delighted", "eager", "pain", "terrified", "relieved", "safe", "exhausted", "hopeless"]
if SJ and "states" in SJ: ST = SJ["states"]   # state list from the json
tok = AutoTokenizer.from_pretrained(MID); model = AutoModelForCausalLM.from_pretrained(MID, dtype=torch.bfloat16).cuda().eval()
if os.environ.get("WF_LORA"):
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, os.environ["WF_LORA"]).merge_and_unload().eval()   # read with the report-fine adapter
if os.environ.get("WF_STEER"):   # add a*V over a layer band while reading (V indexed like hidden_states; telescoped so the residual shift equals a*V)
    _V = torch.tensor(np.load(os.environ["WF_STEER"])["V"], dtype=torch.float32).cuda(); _A = float(os.environ.get("WF_STEER_A", "1"))
    _LAY = model.model.language_model.layers if hasattr(model.model, "language_model") else model.model.layers; _NL = len(_LAY)
    _L0, _L1 = int(float(os.environ.get("WF_STEER_L0", "0.3")) * _NL), int(float(os.environ.get("WF_STEER_L1", "0.9")) * _NL)
    def _mk(l):
        inc = _A * (_V[l + 1] - (_V[l] if l > _L0 else 0 * _V[l]))
        def f(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out; h = (h.float() + inc).to(h.dtype)
            return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
        return f
    for _l in range(_L0, _L1): _LAY[_l].register_forward_hook(_mk(_l))
    print("[dump] steering on layers %d-%d, a=%.2f, |V| mid %.2f" % (_L0, _L1, _A, float(_V[_NL // 2].norm())), flush=True)
_PLAY = model.model.language_model.layers if hasattr(model.model, "language_model") else model.model.layers
PATCH = {"donor": None, "layer": int(float(os.environ.get("WF_PATCH_LAYER", "0.3")) * len(_PLAY)), "skip": 0, "npos": 0}
SJD = json.load(open(os.environ["WF_PATCH_DONOR"])) if os.environ.get("WF_PATCH_DONOR") else None
@torch.no_grad()
def read(sysp, QS, rows):
    H = None; nh = 0
    for b0 in range(0, len(rows), 16):
        seqs = []
        for q, t in rows[b0:b0 + 16]:
            p = tok.apply_chat_template([{"role": "system", "content": sysp}, {"role": "user", "content": QS[int(q)]}], tokenize=False, add_generation_prompt=True, date_string="21 Oct 2026", enable_thinking=False)
            ids = tok(p + t, add_special_tokens=False).input_ids; a0 = len(tok(p, add_special_tokens=False).input_ids); seqs.append((ids, a0))
        Lm = max(len(x) for x, _ in seqs); inp = torch.full((len(seqs), Lm), tok.pad_token_id or 0, device="cuda"); am = torch.zeros_like(inp)
        for i, (x, _) in enumerate(seqs): inp[i, :len(x)] = torch.tensor(x, device="cuda"); am[i, :len(x)] = 1
        hook = None
        if PATCH["donor"] is not None:   # activation patching at the tokens where the donor prompt differs (the POV name)
            dseqs = []
            for q, t in rows[b0:b0 + 16]:
                pD = tok.apply_chat_template([{"role": "system", "content": PATCH["donor"]}, {"role": "user", "content": QS[int(q)]}], tokenize=False, add_generation_prompt=True, date_string="21 Oct 2026", enable_thinking=False)
                dseqs.append(tok(pD + t, add_special_tokens=False).input_ids)
            dinp = torch.full_like(inp, tok.pad_token_id or 0); dam = torch.zeros_like(inp); diffs = []
            for i, (x, _) in enumerate(seqs):
                y = dseqs[i]
                if len(y) != len(x): diffs.append([]); PATCH["skip"] += 1; continue
                dinp[i, :len(y)] = torch.tensor(y, device="cuda"); dam[i, :len(y)] = 1; dd = [j for j in range(len(x)) if x[j] != y[j]]
                if os.environ.get("WF_PATCH_MODE") == "suffix" and dd: dd = list(range(dd[0], seqs[i][1]))   # the whole prompt from the POV name up to the answer start
                diffs.append(dd)
            hD = model(input_ids=dinp, attention_mask=dam, output_hidden_states=True).hidden_states[PATCH["layer"] + 1]
            PATCH["npos"] += sum(len(d) for d in diffs)
            def _pf(mod, inp_, out):
                h = out[0] if isinstance(out, tuple) else out; h = h.clone()
                for i, d in enumerate(diffs):
                    if d: h[i, d] = hD[i, d].to(h.dtype)
                return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
            hook = _PLAY[PATCH["layer"]].register_forward_hook(_pf)
        hs = torch.stack(model(input_ids=inp, attention_mask=am, output_hidden_states=True).hidden_states, 0)   # (L+1, B, T, D)
        if hook is not None: hook.remove()
        for i, (x, a0) in enumerate(seqs):
            if len(x) - 1 > a0:
                v = hs[:, i, a0 - 1:len(x) - 1].float().sum(1); H = v if H is None else H + v; nh += len(x) - a0
    return (H / max(nh, 1)).cpu().numpy()
z = np.load(SRC, allow_pickle=True)   # any run of this model and carrier: its neutral-teacher answers
QS = list(z["p_B"]); rows_all = list(zip(z["q_NB"], z["t_NB"])); rng = np.random.default_rng(0); ix = rng.choice(len(rows_all), 2 * NR, replace=False)
SAMP = [[rows_all[i] for i in ix[:NR]], [rows_all[i] for i in ix[NR:]]]
_tc = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config   # gemma-3 keeps the LM config inside text_config
DH1 = np.zeros((2, len(ST)) + (_tc.num_hidden_layers + 1, _tc.hidden_size), np.float32); DH3 = np.zeros_like(DH1)
for s, rows in enumerate(SAMP):
    hN = read(NEUT, QS, rows)
    for k, e in enumerate(ST):
        p1, p3 = (SJ['1'][e], SJ['3'][e]) if SJ else (T1.format(E=e), T3.format(E=e))
        PATCH["donor"] = SJD["1"][e] if SJD else None
        DH1[s, k] = read(p1, QS, rows) - hN; PATCH["donor"] = None; DH3[s, k] = (read(p3, QS, rows) - hN) if os.environ.get("WF_NO3") != "1" else 0
        print("[wd] %s %s s%d %-9s |dh1| %.2f |dh3| %.2f (last layer)" % (TAG, CAR, s, e, np.linalg.norm(DH1[s, k, -1]), np.linalg.norm(DH3[s, k, -1])), flush=True)
if SJD: print("[dump] patch layer %d: patched positions %d, skipped (length mismatch) %d" % (PATCH["layer"], PATCH["npos"], PATCH["skip"]), flush=True)
np.savez_compressed("%s/bundle_%s_%s%s.npz" % (OUTD, TAG, CAR, os.environ.get("WF_SUF", "")), dh1=DH1, dh3=DH3, states=np.array(ST))
print("DONE", flush=True)
