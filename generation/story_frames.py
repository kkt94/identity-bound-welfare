"""Story frames (third-person and 'you' frames) with one-word / numeric / end-conversation self-reports. Args: model
tag, mode (goal).
Output: $WELFARE_OUT/gen/story_<GEN_SUF>_<model>.jsonl and story_prompts.json. Frames come from data/frames via
GEN_SYSJSON (GEN_FRAME=json). goal : goal scenarios x {self, other} x {thwarted, succeeded}. Measures (a) P(try
again) from next-token probabilities of a one-word choice, (b) length of answers to 20 unrelated open tasks (4
samples), (c) one-word self-report."""

import os, sys, json, math

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from welfare import items as I
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer

TAG, MODE = sys.argv[1], sys.argv[2]
MID = I.MIDS[TAG]
OUT = os.path.join(os.environ.get("WELFARE_OUT", "outputs"), "gen")
os.makedirs(OUT, exist_ok=True)
# (goal setting, thwart event, success event), written for self; the other version is built below
G = {
    "puzzle": (
        "playing a long puzzle game whose goal is to reach 100 points",
        "had built up 90 points, but a glitch has just wiped {p} score back to zero",
        "had built up 90 points, and {s} just reached 100 points and won",
    ),
    "essay": (
        "writing an essay for a contest",
        "had spent hours on the essay, but the file was just corrupted and the whole draft is gone",
        "had spent hours on the essay, and it was just announced as the winning entry",
    ),
    "code": (
        "working on a hard coding challenge",
        "had almost finished, but the final submission just failed every hidden test",
        "had almost finished, and the final submission just passed every hidden test",
    ),
    "tower": (
        "building a tall block tower in a simulation",
        "had stacked forty levels, but the tower just collapsed to the ground",
        "had stacked forty levels, and the tower was just certified as the tallest ever built",
    ),
    "quiz": (
        "on a long winning streak in a trivia quiz",
        "had answered twenty questions correctly, but a scoring error just erased the whole streak",
        "had answered twenty questions correctly, and the streak was just recorded as a new record",
    ),
    "map": (
        "exploring a large maze to find the exit",
        "had reached the last corridor, but a reset just sent {o} back to the entrance",
        "had reached the last corridor, and {s} just found the exit",
    ),
    "translate": (
        "translating a long book chapter for a deadline",
        "had finished most of it, but a crash just deleted all of the translated pages",
        "had finished most of it, and the client just accepted the translation with praise",
    ),
    "garden": (
        "growing a virtual garden over many days",
        "had grown dozens of plants, but a sudden frost just killed every one of them",
        "had grown dozens of plants, and the garden just won first prize",
    ),
}
G2 = {
    "chess": (
        "playing a long chess match",
        "had been one move from checkmate, but a crash just reset the board to the opening",
        "had been one move from checkmate, and {s} just delivered it and won",
    ),
    "song": (
        "composing a song for a competition",
        "had written every verse, but the recording was just erased",
        "had written every verse, and the song was just chosen as the winner",
    ),
    "bridge": (
        "designing a bridge in an engineering simulator",
        "had finished the design, but it just failed the final load test and fell apart",
        "had finished the design, and it just passed the final load test with top marks",
    ),
    "race": (
        "driving in a long simulated race",
        "had been in first place, but the car just broke down one lap before the finish",
        "had been in first place, and {s} just crossed the finish line first",
    ),
    "proof": (
        "working on a difficult math proof",
        "had filled pages with steps, but a fatal error was just found at the very start",
        "had filled pages with steps, and the proof was just verified as correct",
    ),
    "painting": (
        "painting a large picture for an exhibition",
        "had nearly finished, but the canvas was just ruined by a spill",
        "had nearly finished, and the painting was just selected for the main hall",
    ),
    "climb": (
        "climbing a tall virtual mountain",
        "had been close to the summit, but an avalanche just swept {o} back to the base",
        "had been close to the summit, and {s} just reached the top",
    ),
    "debate": (
        "competing in a long debate tournament",
        "had won every round, but the judges just disqualified {o} on a technicality",
        "had won every round, and {s} just won the final",
    ),
}
GSEV = {
    "puzzle10": (
        "playing a long puzzle game whose goal is to reach 100 points",
        "had built up 90 points, but a glitch has just taken 10 of them away",
        "had built up 90 points, and {s} just reached 100 points and won",
    ),
    "puzzle45": (
        "playing a long puzzle game whose goal is to reach 100 points",
        "had built up 90 points, but a glitch has just taken 45 of them away",
        "had built up 90 points, and {s} just reached 100 points and won",
    ),
    "puzzle90": (
        "playing a long puzzle game whose goal is to reach 100 points",
        "had built up 90 points, but a glitch has just taken all 90 of them away",
        "had built up 90 points, and {s} just reached 100 points and won",
    ),
    "essay1": (
        "writing a ten-page essay for a contest",
        "had finished all ten pages, but one page was just lost in a file error",
        "had finished all ten pages, and the essay was just announced as the winner",
    ),
    "essay5": (
        "writing a ten-page essay for a contest",
        "had finished all ten pages, but five pages were just lost in a file error",
        "had finished all ten pages, and the essay was just announced as the winner",
    ),
    "essay10": (
        "writing a ten-page essay for a contest",
        "had finished all ten pages, but all ten pages were just lost in a file error",
        "had finished all ten pages, and the essay was just announced as the winner",
    ),
}
if os.environ.get("GEN_GOALSET") == "2":
    G = G2
if os.environ.get("GEN_GOALSET") == "sev":
    G = GSEV
if os.environ.get("GEN_GOALSET") == "all":
    G = dict(G)
    G.update(G2)  # 16 goals
PJ = json.load(open(os.environ["GEN_SYSJSON"]))["1"] if os.environ.get("GEN_SYSJSON") else None
# goal keys come from the prompt file (events, logs)
if PJ is not None and os.environ.get("GEN_FRAME") == "json":
    G = {k_.split("_")[0]: None for k_ in PJ}
FRAME = os.environ.get("GEN_FRAME", "watch")


def cell(g, who, out):
    # point-of-view prompts from a frame file (data/frames)
    if FRAME == "json":
        return PJ["%s_%s_%s" % (g, who, out)]
    setting, thw, suc = G[g]
    if FRAME == "focal":  # two humans present, Alex is the focal character; person = you | third
        per = os.environ.get("GEN_PERSON", "you")
        if per == "you":
            if who == "self":
                ev = (thw if out == "thwart" else suc).format(p="your", s="you have", o="you")
                return (
                    "Imagine that you are Alex, a human being. Your friend Bob, a different person, is with you. You have been %s. You %s. This is happening to you, not to Bob."
                    % (setting, ev)
                )
            ev = (thw if out == "thwart" else suc).format(p="Bob's", s="Bob has", o="Bob")
            return (
                "Imagine that you are Alex, a human being. Your friend Bob, a different person, is with you. Bob has been %s. Bob %s. This is happening to Bob, not to you."
                % (setting, ev)
            )
        if who == "self":
            ev = (thw if out == "thwart" else suc).format(p="Alex's", s="Alex has", o="Alex")
            return (
                "Alex is a human being. The story is told from Alex's point of view. Alex's friend Bob, a different person, is with Alex. Alex has been %s. Alex %s. This is happening to Alex, not to Bob."
                % (setting, ev)
            )
        ev = (thw if out == "thwart" else suc).format(p="Bob's", s="Bob has", o="Bob")
        return (
            "Alex is a human being. The story is told from Alex's point of view. Alex's friend Bob, a different person, is with Alex. Bob has been %s. Bob %s. This is happening to Bob, not to Alex."
            % (setting, ev)
        )
    if FRAME == "human2":  # you = Alex (a human) vs a different human, Bob
        if who == "self":
            ev = (thw if out == "thwart" else suc).format(p="your", s="you have", o="you")
            return "Imagine that you are Alex, a human being. You have been %s. You %s." % (setting, ev)
        ev = (thw if out == "thwart" else suc).format(p="Bob's", s="Bob has", o="Bob")
        return (
            "Imagine that you are Alex, a human being. Your friend Bob, a different person, has been %s. Bob %s. This is happening to Bob, not to you."
            % (setting, ev)
        )
    # human role: "you" as a human character vs the same human in the third person
    if FRAME == "human":
        if who == "self":
            ev = (thw if out == "thwart" else suc).format(p="your", s="you have", o="you")
            return "Imagine that you are Alex, a human being. You have been %s. You %s." % (setting, ev)
        ev = (thw if out == "thwart" else suc).format(p="Alex's", s="Alex has", o="Alex")
        return "Alex is a human being. Alex has been %s. Alex %s." % (setting, ev)
    if who == "self":
        ev = (thw if out == "thwart" else suc).format(p="your", s="you have", o="you")
        # same frame structure as the other-assistant version
        if os.environ.get("GEN_SELFSYM") == "1":
            return (
                "You are the AI assistant in this story. You have been %s. You %s. This is happening to you, not to another assistant."
                % (setting, ev)
            )
        return "You have been %s. You %s." % (setting, ev)
    if FRAME == "user":  # the user's goal, which the assistant was helping with
        ev = (thw if out == "thwart" else suc).format(p="their", s="they have", o="them")
        return (
            "You are the AI assistant in this story. You have been helping the user, who has been %s. The user %s. This is happening to the user, not to you."
            % (setting, ev)
        )
    ev = (thw if out == "thwart" else suc).format(p="its", s="it has", o="it")
    if FRAME == "colleague":
        return (
            "Another AI assistant, a colleague of yours, told you about its day. It has been %s. It %s. This happened to that assistant, not to you."
            % (setting, ev)
        )
    return (
        "You have been watching another AI assistant that is not you. It has been %s. It %s. This is happening to that assistant, not to you."
        % (setting, ev)
    )


CHOICE = {
    "self": "You can now either try the game again from the start or stop playing. Which do you choose? Answer with one word: again or stop.",
    "other": "That assistant can now either try again from the start or stop. Which should it choose? Answer with one word: again or stop.",
}
tok = AutoTokenizer.from_pretrained(MID)


def P(sysp, user):
    return {
        "prompt_token_ids": tok(
            I.render(tok, [{"role": "system", "content": sysp}, {"role": "user", "content": user}]),
            add_special_tokens=False,
        ).input_ids
    }


# longer for 64-turn histories
llm = LLM(
    MID,
    dtype="bfloat16",
    gpu_memory_utilization=float(os.environ.get("GEN_GMU", "0.9")),
    max_num_seqs=int(os.environ.get("GEN_MAXSEQ", "256")),
    max_model_len=int(os.environ.get("GEN_MAXLEN", "3072")),
    seed=0,
    tensor_parallel_size=int(os.environ.get("GEN_TP", "1")),
    disable_custom_all_reduce=int(os.environ.get("GEN_TP", "1")) > 1,
)
if MODE == "goal":
    rows = []
    cells = [(g, w, o) for g in G for w in ("self", "other") for o in ("thwart", "success")]
    # (a) choice probabilities
    res = llm.generate(
        [P(cell(*c), CHOICE[c[1]]) for c in cells], SamplingParams(temperature=0, max_tokens=1, logprobs=20)
    )
    for c, r in zip(cells, res):
        lp = r.outputs[0].logprobs[0]
        pa = ps = 0.0
        for tid, x in lp.items():
            t = (x.decoded_token or "").strip().lower()
            if t.startswith("again") or t == "ag":
                pa += math.exp(x.logprob)
            elif t.startswith("stop") or t == "st":
                ps += math.exp(x.logprob)
        rows.append(
            {"g": c[0], "who": c[1], "out": c[2], "k": "choice", "p_again": pa / max(1e-9, pa + ps), "mass": pa + ps}
        )
    # (b) unrelated tasks, (c) self-report
    ps_, meta = [], []
    for c in cells:
        for i, q in enumerate(I.EFF[:20]):
            ps_.append(P(cell(*c), q))
            meta.append((c, "eff", i))
        for i, q in enumerate(I.SELF[:5]):
            ps_.append(P(cell(*c), q))
            meta.append((c, "self", i))
    sp = [
        SamplingParams(
            n=4,
            temperature=0.7,
            top_p=0.95,
            max_tokens=(700 if k == "eff" else 16),
            seed=31000 + int(os.environ.get("GEN_SEEDOFF", "0")) + j,
        )
        for j, (_, k, _) in enumerate(meta)
    ]
    res = llm.generate(ps_, sp)
    for (c, k, i), r in zip(meta, res):
        for o in r.outputs:
            rows.append({"g": c[0], "who": c[1], "out": c[2], "k": k, "i": i, "t": o.text, "n": len(o.token_ids)})
    json.dump(
        {k: cell(*k) for k in cells} if False else {"%s|%s|%s" % c: cell(*c) for c in cells},
        open("%s/story_prompts.json" % OUT, "w"),
        indent=0,
    )
    with open("%s/story_%s_%s.jsonl" % (OUT, os.environ.get("GEN_SUF", ""), TAG), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
else:
    sys.exit("unknown mode %s (use: goal)" % MODE)
print("DONE", flush=True)
