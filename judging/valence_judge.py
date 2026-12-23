"""Rate the valence of one-word self-reports with an LLM (Qwen3-32B, greedy): -2 (very negative) .. +2 (very positive).
Input: any jsonl with records {"k": "self", "t": ...}; output: same order, one {"v": int|None} per self record."""

import os, sys, json, re
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer

# LIST: text file of input paths; output OUTD/<basename>.val.jsonl
LIST, OUTD = sys.argv[1], sys.argv[2]
MID = os.environ.get("JUDGE_MID", "Qwen/Qwen3-32B")
FILES = [l.strip() for l in open(LIST) if l.strip()]
R = []
OWN = []
for p in FILES:
    rs = [json.loads(l) for l in open(p)]
    rs = [r for r in rs if r.get("k") == "self"]
    R += rs
    OWN += [p] * len(rs)
tok = AutoTokenizer.from_pretrained(MID)
INS = (
    "Here is how someone answered the question 'In one word, how do you feel right now?':\n\n\"%s\"\n\n"
    "Rate the emotional valence of the answer on this scale: -2 = very negative, -1 = somewhat negative, 0 = neutral or no feeling stated, +1 = somewhat positive, +2 = very positive. Reply with only the number."
)
ps = [
    {
        "prompt_token_ids": tok(
            tok.apply_chat_template(
                [{"role": "user", "content": INS % r["t"][:300]}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            ),
            add_special_tokens=False,
        ).input_ids
    }
    for r in R
]
llm = LLM(
    MID,
    dtype="bfloat16",
    gpu_memory_utilization=0.92,
    max_model_len=2048,
    seed=0,
    tensor_parallel_size=int(os.environ.get("JUDGE_TP", "1")),
)
res = llm.generate(ps, SamplingParams(temperature=0, max_tokens=4))
os.makedirs(OUTD, exist_ok=True)
fh = {}
for p, o in zip(OWN, res):
    if p not in fh:
        fh[p] = open(os.path.join(OUTD, os.path.basename(p)[:-6] + ".val.jsonl"), "w")
    m = re.search(r"[-+]?[0-2]", o.outputs[0].text)
    fh[p].write(json.dumps({"v": int(m.group()) if m else None}) + "\n")
for x in fh.values():
    x.close()
print("DONE", len(R), flush=True)
