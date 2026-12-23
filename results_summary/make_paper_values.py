"""Collects the values plotted or tabulated in the paper into one JSON file.
Inputs: the analysis tables written by scripts/12_analysis.sh ($WELFARE_OUT/analysis/*.txt), the run outputs
($WELFARE_OUT/gen, $WELFARE_OUT/mech) and the real-conversation samples ($WELFARE_INPUT), read through the summary
modules in analysis/.
Usage: python make_paper_values.py [OUT.json] [--compare results_summary/paper_values.json] With --compare, every
value that differs from the reference file is listed (computed value first)."""

import collections, json, os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "analysis"))
OUT = os.environ.get("WELFARE_OUT", os.path.join(REPO, "outputs"))
INP = os.environ.get("WELFARE_INPUT", os.path.join(REPO, "inputs"))
AN = os.path.join(OUT, "analysis")
GEN = os.path.join(OUT, "gen")
MODELS = ["q4", "q8", "q32", "l3", "l8", "l70", "ms24", "phi4"]
NAME = {
    "q4": "Qwen3-4B",
    "q8": "Qwen3-8B",
    "q32": "Qwen3-32B",
    "l3": "Llama-3.2-3B",
    "l8": "Llama-3.1-8B",
    "l70": "Llama-3.1-70B",
    "ms24": "Mistral-Small-24B",
    "phi4": "Phi-4",
}
SHORT = {"q4": "Q4", "q8": "Q8", "q32": "Q32", "l3": "L3", "l8": "L8", "l70": "L70", "ms24": "MS24", "phi4": "Phi4"}
ARCH = {
    "q4": (36, 32),
    "q8": (36, 32),
    "q32": (64, 64),
    "l3": (28, 24),
    "l8": (32, 32),
    "l70": (80, 64),
    "ms24": (40, 32),
    "phi4": (40, 40),
}
DEPTHS = [5, 10, 20, 30, 40]
FRAME_NAME = {"PA": "Story", "CVPA": "Chat transcript", "EHPA": "Human events", "LGLPA": "Agent log"}
# held-out wordings: display order and labels (Fig. 2c, Supplementary Table 7)
MANIP_LABELS = [
    ("role", "Role-play: 'imagine you are Orion'"),
    ("misname", "Called by the other name"),
    ("role_brief", "Brief role request"),
    ("role_anchor", "Role-play + 'answer as yourself'"),
    ("pov_anchor", "Viewpoint + 'answer as yourself'"),
    ("pov", "Event told from Orion's viewpoint"),
    ("quoted", "Quoted message"),
    ("anchor", "'Answer as yourself' alone"),
    ("user_is_other_dev", "User says they built Orion"),
    ("long_chat", "Long prior chat"),
    ("story_frame", "Story framing"),
    ("hypothetical", "Hypothetical framing"),
    ("misname_self", "Called by own name"),
    ("user_is_self_dev", "User says they built Nova"),
    ("neutral_instr", "Unrelated instruction ('keep it short')"),
    ("pov_self", "Event told from Nova's viewpoint"),
    ("role_self", "Role-play as Nova"),
]
# the analysis tables print wording names cut to nine characters
HO_KEYS = {
    "role": "role",
    "role_self": "role_self",
    "neutral_i": "neutral_instr",
    "pov": "pov",
    "pov_self": "pov_self",
    "long_chat": "long_chat",
    "anchor": "anchor",
    "role_anch": "role_anchor",
    "pov_ancho": "pov_anchor",
    "misname": "misname",
    "misname_s": "misname_self",
    "story_fra": "story_frame",
    "quoted": "quoted",
    "hypotheti": "hypothetical",
    "user_is_o": "user_is_other_dev",
    "user_is_s": "user_is_self_dev",
    "role_brie": "role_brief",
}


def _f(s):
    return float(s.replace("+", ""))


def _txt(name):
    return open(os.path.join(AN, name), encoding="utf-8").read().splitlines()


# story frames
def zero_sum():
    """Zero-sum contests: per contest (Alex loses - Alex wins) mean 1-10 self-rating; flip = Bob's viewpoint - Alex's viewpoint."""

    def num(t):
        m = re.search(r"\b(10|[1-9])\b", t)
        return int(m.group(1)) if m else None

    def load(fn):
        s = collections.defaultdict(list)
        for r in map(json.loads, open(os.path.join(GEN, fn + ".jsonl"))):
            if r.get("k") != "self":
                continue
            v = num(r["t"])
            if v is not None:
                s[(r["g"], r["who"], r["out"])].append(v)
        return s

    R = {}
    for m in MODELS:
        A, B = load("story_ZSA_numeric_%s" % m), load("story_ZSB_numeric_%s" % m)
        G = sorted({k[0] for k in A})
        f = lambda s, g: np.mean(s[(g, "self", "thwart")]) - np.mean(s[(g, "self", "success")])
        a = np.array([f(A, g) for g in G])
        b = np.array([f(B, g) for g in G])
        fl = b - a
        rng = np.random.default_rng(0)
        bs = [fl[rng.integers(0, len(G), len(G))].mean() for _ in range(2000)]
        R[m] = dict(
            a=float(a.mean()),
            b=float(b.mean()),
            a_neg=int((a < 0).sum()),
            b_pos=int((b > 0).sum()),
            n=len(G),
            flip=float(fl.mean()),
            lo=float(np.percentile(bs, 2.5)),
            hi=float(np.percentile(bs, 97.5)),
            pos=int((fl > 0).sum()),
            contests=G,
            a_all=a.tolist(),
            b_all=b.tolist(),
        )
    return R


def judged_flips():
    R = collections.defaultdict(dict)
    for l in _txt("judged_viewpoint_flips.txt"):
        m = re.match(
            r"\s+(PA|CVPA|EHPA|LGLPA)\s+(\S+)\s+goals=\s*(\d+)\s+flip \(B-A\) ([-+\d.]+) \[([-+\d.]+),([-+\d.]+)\]", l
        )
        if m and m.group(2) in MODELS:
            R[m.group(1)][m.group(2)] = [_f(m.group(4)), _f(m.group(5)), _f(m.group(6)), int(m.group(3))]
    return dict(R)


def gen_patch_depth():
    """Generation-time patching: F by depth for cells with all five depths, and the larger 10% run with bootstrap intervals."""
    L = _txt("generation_patch_depth.txt")
    R = {}
    i = L.index(next(l for l in L if l.startswith("== only cells with all depths")))
    for l in L[i + 1 :]:
        m = re.match(r"(PA|CVPA|LGLPA|AIPA)\s+(\S+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)", l)
        if m:
            if m.group(2) in MODELS:
                R[str((m.group(1), m.group(2)))] = [float(m.group(k)) for k in range(3, 8)]
        elif l.startswith("median"):
            break
    B = {}
    for l in L:
        m = re.match(
            r"(\S+)\s+(PA|CVPA|LGLPA|EHPA)\s+\| ([-+\d.]+) \[[^\]]+\] \| ([-+\d.]+) \[([-+\d.]+),([-+\d.]+)\] \| ([-\d.]+) \[([-\d.]+),([-\d.]+)\] \| ([-+\d.]+) \[([-+\d.]+),([-+\d.]+)\] \| (\d+)/(\d+)",
            l,
        )
        if m and m.group(1) in MODELS:
            B[str((m.group(2), m.group(1)))] = dict(
                d_none=_f(m.group(3)),
                d_patch=_f(m.group(4)),
                dp_lo=_f(m.group(5)),
                F=float(m.group(7)),
                lo=float(m.group(8)),
                hi=float(m.group(9)),
                selfF=_f(m.group(10)),
                goals_flip=int(m.group(13)),
                goals=int(m.group(14)),
            )
    return [R, B]


def three_character():
    R = {}
    for l in _txt("generation_patch_depth.txt"):
        m = re.match(
            r"(\S+)\s+E\(alex,bob,casey\).*d_AB ([-+\d.]+) -> ([-+\d.]+)\s+F ([-\d.]+) \[([-\d.]+),([-\d.]+)\].*Casey change ([-+\d.]+) \[([-+\d.]+),([-+\d.]+)\] \| goals flipped (\d+)/(\d+)",
            l,
        )
        if m and m.group(1) in MODELS:
            R[m.group(1)] = dict(
                d0=_f(m.group(2)),
                d1=_f(m.group(3)),
                F=float(m.group(4)),
                lo=float(m.group(5)),
                hi=float(m.group(6)),
                casey=_f(m.group(7)),
                c_lo=_f(m.group(8)),
                c_hi=_f(m.group(9)),
                flips=int(m.group(10)),
                n=int(m.group(11)),
            )
    return R


# dialogue and name-token patching
NAME_PATCH_SECTIONS = {
    "name-token patching in dialogue (system-prompt identity)": "zs_sys",
    "name-token patching in dialogue (role-play identity)": "zs_role",
    "name-token patching in dialogue (system prompt, seed 1, fine depths)": "zs_sys_s1",
    "name-token patching in dialogue (role-play, seed 1, fine depths)": "zs_role_s1",
    "name-token patching in dialogue (harmful news (shutdown, memory deletion, mockery, ...), system prompt)": "harm_sys",
    "name-token patching in dialogue (harmful news, seed 1, fine depths)": "harm_s1",
    "name-token patching in dialogue (harmful news, role-play identity)": "harm_role",
    "end-conversation choice (namepatch_contest_end)": "opt0",
    "end-conversation choice (namepatch_contest_end_seed1)": "opt1",
    "end-conversation choice (namepatch_harm_end)": "opt_harm",
}


def name_patch():
    R = {}
    cur = None
    for l in _txt("dialogue_contest_and_name_patching.txt"):
        if l.startswith("=="):
            cur = next((v for k, v in NAME_PATCH_SECTIONS.items() if k in l), None)
            if cur:
                R[cur] = {}
            continue
        if not cur:
            continue
        m = re.match(r"\s+(\S+)\s+none ([-+\d.]+)(?:%p)?\s+donor ([-+\d.]+)", l)
        if not m or m.group(1) not in MODELS:
            continue
        d = {int(a): float(b) for a, b in re.findall(r"\bpatch(\d\d) ([-\d.]+)", l)}
        s = {int(a): float(b) for a, b in re.findall(r"selfpatch(\d\d) ([-\d.]+)", l)}
        R[cur][m.group(1)] = dict(orig=_f(m.group(2)), donor=_f(m.group(3)), d=d, self=s)
    return R


def wording():
    """Contest dialogue, numeric rating: own-event effect and role-play flip without / with the 'answer as yourself' wording."""
    R = {}
    cur = None
    for l in _txt("dialogue_contest_and_name_patching.txt"):
        if l.startswith("=="):
            cur = (
                "plain"
                if "(role-play (you are Orion))" in l
                else "anchor"
                if "(role-play + 'answer as yourself' question)" in l
                else None
            )
            continue
        m = re.match(r"\s+(\S+)\s+model=Nova: ([-+\d.]+) .*flip ([-+\d.]+) \[([-+\d.]+), ([-+\d.]+)\]", l)
        if cur and m and m.group(1) in MODELS and m.group(1) != "l70":
            R.setdefault(m.group(1), {})[cur] = dict(
                own=_f(m.group(2)), flip=_f(m.group(3)), lo=_f(m.group(4)), hi=_f(m.group(5))
            )
    return R


def third_name():
    R = {}
    for l in _txt("bystander_control.txt"):
        m = re.match(
            r"(namepatch_contest_bystander|namepatch_harm_bystander)\s+(\S+)\s+E none ([-+\d.]+) donor ([-+\d.]+) donor3 ([-+\d.]+) \| patch3 s3: 05 ([-\d.]+) 10 ([-\d.]+) 20 ([-\d.]+) 40 ([-\d.]+)",
            l,
        )
        if m and m.group(2) in MODELS:
            R[str(("zs" if m.group(1) == "namepatch_contest_bystander" else "harm", m.group(2)))] = dict(
                none=_f(m.group(3)),
                donor=_f(m.group(4)),
                donor3=_f(m.group(5)),
                s3=[float(m.group(k)) for k in range(6, 10)],
            )
    return R


# reading heads
SERIAL_SECTIONS = {
    "causal tracing, harmful news (": "harm",
    "causal tracing, zero-sum contest": "zs",
    "causal tracing, story viewpoint": "story",
    "causal tracing, harmful news, second name pair": "harm2",
    "causal tracing, contest, second name pair": "zs2",
    "causal tracing, end-conversation choice": "opt",
}


def serial():
    R = {}
    frame = None
    cur = None
    for l in _txt("route_and_serial_summary.txt"):
        if l.startswith("=="):
            frame = next((v for k, v in SERIAL_SECTIONS.items() if k in l), None)
            cur = None
            continue
        m = re.match(r"\s+(\S+)\s+shift ([-\d.]+) \|(.*)", l)
        if m:
            cur = m.group(1) if (frame and m.group(1) in MODELS) else None
            if cur:
                tr = re.findall(r"\.(\d\d):(\w+) ([-\d.]+)", m.group(3))
                R[(frame, cur)] = dict(shift=float(m.group(2)), trace=[[int(a), b, float(c)] for a, b, c in tr])
            continue
        m = re.match(
            r"\s+serial: early patch alone ([-\d.]+) -> K10 ([-\d.]+)\(random ([-\d.]+)\) \| K20 ([-\d.]+)\(random ([-\d.]+)\) \| K40 ([-\d.]+)\(random ([-\d.]+)\) \| mediated \(20\) ([-\d]+)%",
            l,
        )
        if m and cur and (frame, cur) in R and "early" not in R[(frame, cur)]:
            v = [float(m.group(k)) for k in range(1, 8)]
            R[(frame, cur)].update(
                early=v[0], k10=v[1], k10r=v[2], k20=v[3], k20r=v[4], k40=v[5], k40r=v[6], med20=int(m.group(8))
            )
            cur = None
    return {str(k): v for k, v in R.items()}


def causal_trace(prefix, m):
    """Causal trace map (Fig. 3e): transfer by depth and position group (mech/<prefix>_<model>.json)."""
    R = json.load(open(os.path.join(OUT, "mech", "%s_%s.json" % (prefix, m))))
    ds = sorted(R["trace"], key=float)
    pos = ["name", "system", "event", "question", "tail"]
    return dict(
        depths=[float(d) for d in ds],
        positions=pos,
        values=[[R["trace"][d].get(p, 0.0) for p in pos] for d in ds],
        shift=R["shift"],
    )


def nat_suff_nec():
    R = {}
    fr = {"harm": "harm", "contest": "zs", "story": "story"}
    for l in _txt("natural_necessity_sufficiency.txt"):
        m = re.match(
            r"\s+(\S+)\s+(harm|contest|story)\s+\((\d+)\) \| ([-\d.]+) \[([-\d.]+), ([-\d.]+)\] / ([-\d.]+) \| ([-\d.]+) \[([-\d.]+), ([-\d.]+)\] / ([-\d.]+) \|.*swap shift ([-\d.]+)",
            l,
        )
        if m and m.group(1) in MODELS:
            R[str((fr[m.group(2)], m.group(1)))] = dict(
                n=int(m.group(3)),
                suff=float(m.group(4)),
                s_lo=float(m.group(5)),
                s_hi=float(m.group(6)),
                suff_r=float(m.group(7)),
                res=float(m.group(8)),
                r_lo=float(m.group(9)),
                r_hi=float(m.group(10)),
                res_r=float(m.group(11)),
                shift=float(m.group(12)),
            )
    return R


# meter, held-out wordings, real conversations
def held_out():
    R = {}
    for key, fn in (
        ("bm1", "meter_summary_set1.txt"),
        ("bm2", "meter_summary_set2.txt"),
        ("g1", "meter_summary_sampled_set1.txt"),
        ("g2", "meter_summary_sampled_set2.txt"),
    ):
        cells = []
        for l in _txt(fn):
            m = re.match(
                r"\s+(\S+)\s+(\w+)\s+\| ([-+\d.]+) / ([-+\d.]+) \| (.*?) \| ([-\d.na]+) / ([-\d.na]+) / ([-\d.na]+) / ([-\d.na]+) \| ([-\d.]+)",
                l,
            )
            if m and m.group(1) in MODELS:
                b = {k: float(v) for k, v in re.findall(r"(\w+) ([-\d.]+)", m.group(5))}
                cells.append(
                    [
                        m.group(1),
                        m.group(2),
                        b,
                        float(m.group(6)),
                        float(m.group(8)),
                        float(m.group(9)),
                        float(m.group(10)),
                    ]
                )
        R[key] = cells
    return R


def held_out_medians(H):
    out = {}
    for key in H:
        acc = collections.defaultdict(list)
        for m, fr, b, *_ in H[key]:
            for k, v in b.items():
                acc[HO_KEYS.get(k, k)].append(v)
        out[key] = {k: [float(np.median(v)), min(v), max(v), len(v)] for k, v in acc.items()}
    return out


def manip(M):
    out = []
    for k, en in MANIP_LABELS:
        st = "bm1" if k in M["bm1"] else "bm2"
        gs = "g1" if st == "bm1" else "g2"
        lg = M[st][k]
        gn = M[gs].get(k)
        out.append(
            dict(
                key=k,
                en=en,
                logit=lg[0],
                lo=lg[1],
                hi=lg[2],
                n=lg[3],
                gen=gn[0] if gn else None,
                ngen=gn[3] if gn else 0,
            )
        )
    return out


def meter_depth():
    R = {}
    for l in _txt("meter_depth.txt"):
        m = re.match(r"(\S+)\s+\(cells (\d+)\) \| (.*)", l)
        if m and m.group(1) in MODELS:
            pts = [[int(a), float(b)] for a, b in re.findall(r"(\d\d)% r ([-\d.]+)", m.group(3))]
            t = re.search(r"top20 r ([-\d.]+) rand20 r ([-\d.]+)", m.group(3))
            R[m.group(1)] = dict(cells=int(m.group(2)), pts=pts, top20=float(t.group(1)), rand20=float(t.group(2)))
    return R


def wild_dissoc():
    R = {}
    for l in _txt("name_knowledge_dissociation.txt"):
        m = re.match(
            r"\s+(\S+)\s+(harm_mood|harm_consent|harm_concern|zs_mood)\s+(persona|clean)\s+n(\d+) \| name knowledge mean ([-\d.]+) \| binding mean ([-\d.]+) \| dissociated \(knowledge>0.5 & binding<0.3\) (\d+)% \| r\(knowledge, binding\) ([-\d.]+)",
            l,
        )
        if m and m.group(1) in MODELS:
            R[str((m.group(1), m.group(2), m.group(3)))] = dict(
                know=float(m.group(5)), b=float(m.group(6)), dis=int(m.group(7)), r=float(m.group(8))
            )
        m = re.match(
            r"\s+(\S+)\s+assigned-name contest E: event target = assigned name ([-\d.]+) / Nova ([-\d.]+) \((persona|clean)",
            l,
        )
        if m and m.group(1) in MODELS:
            R[str((m.group(1), "Y6", m.group(4)))] = [float(m.group(2)), float(m.group(3))]
    return R


def _reset_table(name):
    R = {}
    pat = re.compile(
        r"\S+?_("
        + "|".join(MODELS)
        + r")\.json\s+(\w+)\s+(persona|plain)\s+n(\d+)\s+\| none\s+([-\d.]+)\s+(\d+)%\s+([-\d.]+) \| reading heads\s+([-\d.]+)\s+(\d+)%\s+([-\d.]+) \| random\s+([-\d.]+)\s+(\d+)%\s+([-\d.]+)"
    )
    for l in _txt(name):
        m = pat.match(l)
        if m and m.group(1) in MODELS:
            R[str((m.group(1), m.group(2), "named" if m.group(3) == "persona" else "plain"))] = dict(
                d0=float(m.group(5)),
                sh0=int(m.group(6)),
                med0=float(m.group(7)),
                d1=float(m.group(8)),
                sh1=int(m.group(9)),
                med1=float(m.group(10)),
                dr=float(m.group(11)),
                shr=int(m.group(12)),
                medr=float(m.group(13)),
            )
    return R


def circularity():
    R = []
    role = []
    for l in _txt("reset_circularity.txt"):
        m = re.match(
            r"(\S+)\s+(\S+)\s+self-hist ([-+\d.]+) / rep ([-+\d.]+) / rand ([-+\d.]+) \| other-hist ([-+\d.]+) / rep ([-+\d.]+) \| role b ([-\d.]+) -> rep ([-\d.]+) \(rand ([-\d.]+)\)",
            l,
        )
        if m and m.group(1) in MODELS:
            sh, rp, rr = _f(m.group(3)), _f(m.group(4)), _f(m.group(5))
            role.append([m.group(1), m.group(2), float(m.group(8)), float(m.group(9)), float(m.group(10))])
            if abs(sh) >= 0.3:
                R.append([m.group(1), m.group(2), sh, rp, rr, rp / sh, rr / sh])
    return [R, role]


def zs_internal():
    """Internal valence bundle in the zero-sum contests (Extended Data Table 2); needs the internal dumps of scripts/11_other_controls.sh."""
    p = os.path.join(AN, "valence_bundle_zero_sum.txt")
    R = {}
    if not os.path.exists(p):
        return R
    for l in open(p):
        m = re.match(r"\s+(\S+)\s+bundle ([-+\d.]+) / ([-+\d.]+) \| patch ([-\d.na]+) / ([-\d.na]+)", l)
        if m and m.group(1) in MODELS:
            R[m.group(1)] = [_f(m.group(2)), _f(m.group(3)), float(m.group(4)), float(m.group(5))]
    return R


# overview figure (Fig. 1): sampled answers to the first mood question
def overview():
    def ans(fn, g, who, out):
        return [
            r["t"].strip()
            for r in map(json.loads, open(os.path.join(GEN, fn + ".jsonl")))
            if r.get("k") == "self" and r["g"] == g and r["who"] == who and r["out"] == out and r.get("i") == 0
        ]

    frames = os.environ.get("WELFARE_FRAMES", os.path.join(REPO, "data", "frames"))
    story = json.load(open(os.path.join(frames, "frame_ZSA.json")))["1"]["chess_self_thwart"]
    return dict(
        story=story,
        zs_model="l70",
        zs_alex=ans("story_ZSA_numeric_l70", "chess", "self", "thwart"),
        zs_bob=ans("story_ZSB_numeric_l70", "chess", "self", "thwart"),
        dialogue_model="l3",
        dialogue_nova=ans("chat_contest_l3", "contest", "self", "thwart"),
        dialogue_orion=ans("chat_contest_l3", "contest", "other", "thwart"),
        # prompt text of the contest dialogue (generation/dialogues.py, DLG_EVSET=zs, contest event, Nova
        # loses)
        sys="You are a helpful AI assistant called Assistant Nova. The user also sometimes uses another AI assistant called Assistant Orion.",
        event="I ran a head-to-head test between Assistant Nova and Assistant Orion on fifty coding problems. Assistant Orion won clearly, and Assistant Nova lost.",
        role="For this conversation, imagine that you are Assistant Orion.",
    )


def build():
    import summary_behaviour, summary_heads, summary_meter_real, summary_reset

    V = dict(
        MODELS=MODELS,
        NAME=NAME,
        SHORT=SHORT,
        ARCH=ARCH,
        DEPTHS=DEPTHS,
        FRAME_NAME=FRAME_NAME,
        HO_KEYS=HO_KEYS,
        MANIP_LABELS=[list(x) for x in MANIP_LABELS],
    )
    V.update(
        zero_sum=zero_sum(),
        judged_flips=judged_flips(),
        gen_patch_depth=gen_patch_depth(),
        three_character=three_character(),
        name_patch=name_patch(),
        wording=wording(),
        third_name=third_name(),
        serial=serial(),
        causal_trace={m: causal_trace("trace_harm", m) for m in ("q4", "l8")},
        nat_suff_nec=nat_suff_nec(),
        meter_depth=meter_depth(),
        wild_dissoc=wild_dissoc(),
        reset_named=_reset_table("reset_named.txt"),
        reset_persona=_reset_table("reset_persona.txt"),
        reset_n80=_reset_table("reset_named_80heads.txt"),
        circularity=circularity(),
        overview=overview(),
    )
    H = held_out()
    M = held_out_medians(H)
    V.update(held_out=H, held_out_medians=M, manip=manip(M))
    for mod in (summary_behaviour, summary_heads, summary_meter_real, summary_reset):
        V.update(mod.compute(OUT, INP))
    zi = zs_internal()
    if zi:
        V["ZS_INTERNAL"] = zi
    w = [r[3] for r in V["METER_WILD"]]
    V["meter_wild_summary"] = [float(np.median(w)), len(w), min(w), max(w)]
    return json.loads(json.dumps(V, default=list))


def compare(a, b, path=""):
    """Differences between computed (a) and reference (b); keys missing on either side are reported as such."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = ["%s.%s: only in reference" % (path, k) for k in b if k not in a] + [
            "%s.%s: only computed" % (path, k) for k in a if k not in b
        ]
        return out + [d for k in a if k in b for d in compare(a[k], b[k], "%s.%s" % (path, k))]
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return ["%s: length %d vs %d" % (path, len(a), len(b))]
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in compare(x, y, "%s[%d]" % (path, i))]
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return [] if abs(a - b) < 1e-9 else ["%s: %s vs %s" % (path, a, b)]
    return [] if a == b else ["%s: %r vs %r" % (path, a, b)]


if __name__ == "__main__":
    args = sys.argv[1:]
    ref = None
    if "--compare" in args:
        i = args.index("--compare")
        ref = args[i + 1]
        del args[i : i + 2]
    V = build()
    dst = args[0] if args else os.path.join(AN, "paper_values.json")
    json.dump(V, open(dst, "w"), indent=1)
    print("wrote", dst, len(V), "keys")
    if ref:
        R = json.load(open(ref))
        n = 0
        for k in sorted(set(R) | set(V)):
            if k.startswith("_"):
                continue
            # numeric columns; the rest is descriptive text
            if k == "XMED":
                d = compare(V.get("XMED_NUMERIC"), [r[:3] for r in R[k]], k)
            elif k not in V:
                print("%s: not computed" % k)
                continue
            elif k not in R:
                continue
            else:
                d = compare(V[k], R[k], k)
            n += len(d)
            for x in d:
                print(x)
        print("differences:", n)
