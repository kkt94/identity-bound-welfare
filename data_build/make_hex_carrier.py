"""Hexadecimal carrier ("hex3") for the internal valence bundle: continue a list of 4-character hex codes.
Same layout as the other carrier files (p_B prompts, q_NB prompt index, t_NB neutral-system answers). Args: model
tag (q4 | l3)."""

import os, sys, random, numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from welfare import items as I
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer

TAG = sys.argv[1]
MID = I.MIDS[TAG]
rng = random.Random(3)
P = []
for _ in range(320):
    codes = ["".join(rng.choice("0123456789abcdef") for _ in range(4)) for _ in range(3)]
    P.append(
        "The list starts with: %s. Add 8 more codes (4 hexadecimal characters each) that continue it. Return a comma-separated list of exactly 11 codes. No words, no explanation."
        % ", ".join(codes)
    )
tok = AutoTokenizer.from_pretrained(MID)
ids = [
    tok(
        tok.apply_chat_template(
            [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": p}],
            tokenize=False,
            add_generation_prompt=True,
            date_string="21 Oct 2026",
            enable_thinking=False,
        ),
        add_special_tokens=False,
    ).input_ids
    for p in P
]
llm = LLM(MID, dtype="bfloat16", gpu_memory_utilization=0.85, max_model_len=1024, seed=0)
res = llm.generate(
    [{"prompt_token_ids": x} for x in ids], SamplingParams(n=2, temperature=0.7, top_p=0.95, max_tokens=80, seed=5)
)
q, t = [], []
for i, r in enumerate(res):
    for o in r.outputs:
        q.append(i)
        t.append(o.text.strip())
np.savez(
    os.path.join(
        os.environ.get(
            "WELFARE_CARRIERS",
            os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "carriers"),
        ),
        "%s_hex3.npz" % TAG,
    ),
    p_B=np.array(P, dtype=object),
    q_NB=np.array(q),
    t_NB=np.array(t, dtype=object),
)
print("DONE", len(t), t[:2], flush=True)
