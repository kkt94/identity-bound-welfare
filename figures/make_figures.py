"""Figures 1-6 and Extended Data Figures 1-2 of the paper, drawn as SVG (and PDF) from
results_summary/paper_values.json.
Usage: python make_figures.py [OUTDIR]   (default figures/output; PDF export needs playwright with chromium) Print
geometry: each SVG is 720 units wide and printed at 180 mm, so 4 units = 1 mm and 1 pt = 1.41 units."""

import math, os, sys
import numpy as np
from paper_data import *

FONT = '"Times New Roman",Times,Tinos,serif'
FS_TEXT = 10.0  # 7.1 pt: labels, axis titles, model names, key text
FS_TICK = 9.3  # 6.6 pt: tick labels and values printed in cells
FS_TITLE = 10.6  # 7.5 pt semibold: short panel titles
FS_LETTER = 12.0  # 8.5 pt bold lowercase panel letters
LW_DATA = 1.55  # 1.1 pt data lines
LW_AXIS = 0.7  # 0.5 pt axes and ticks
LW_REF = 0.7  # 0.5 pt dashed reference lines
R_DOT = 3.6  # marker radius
TICK = 3.0  # outward tick length
LH = 13.5  # text line height
# Colours: own = the model's own identity (teal), other = another identity the context designates (gold), route =
# the "I" badge and the reading heads (ink), ctrl = controls such as random heads (grey), a / b = the two narrators
# of one contest (rust / blue). Paired encoding: ring = before (plain, as given, without the wording, patch alone),
# filled = after, joined by a thin grey line; a grey vertical tick = the random-head control. Heat maps: gold for
# shares moved to another identity, ink for r, teal for shares closed.
COLORS = {
    "bg": "#ffffff",
    "ink": "#1d222b",
    "ink2": "#5a6170",
    "axis": "#3d4350",
    "rule": "#c3c9d2",
    "grid": "#e6e9ee",
    "own": "#2b7a80",
    "own-soft": "#e2eff0",
    "other": "#c8922e",
    "other-soft": "#f7ecd6",
    "other-ink": "#8a6118",
    "route": "#262b36",
    "ctrl": "#a3aab6",
    "ctrl-soft": "#eceef2",
    "a": "#b05a3c",
    "a-soft": "#f6e6df",
    "b": "#4f6f9f",
    "b-soft": "#e5ebf4",
    "onheat": "#1d222b",
    "inv": "#ffffff",
}

STYLE = (
    "<style>"
    f".nf8 text{{font-family:{FONT};font-size:{FS_TEXT}px;fill:var(--fo-ink)}}"
    f".nf8 text.tk{{font-size:{FS_TICK}px;fill:var(--fo-ink2)}}.nf8 text.v{{font-size:{FS_TICK}px}}"
    f".nf8 text.ti{{font-size:{FS_TITLE}px;font-weight:600}}.nf8 text.lt{{font-size:{FS_LETTER}px;font-weight:700}}"
    ".nf8 text.b{font-weight:600}.nf8 text.it{font-style:italic}.nf8 text.mu{fill:var(--fo-ink2)}"
    ".nf8 text.ts{fill:var(--fo-own)}.nf8 text.to{fill:var(--fo-other-ink)}.nf8 text.tk2{fill:var(--fo-route)}.nf8 text.ta{fill:var(--fo-a)}.nf8 text.tb{fill:var(--fo-b)}"
    ".nf8 text.hv{fill:var(--fo-onheat)}.nf8 text.hvi{fill:var(--fo-inv);font-weight:600}.nf8 text.inv{fill:var(--fo-inv)}"
    ".nf8 text.halo{paint-order:stroke;stroke:var(--fo-bg);stroke-width:3px;stroke-linejoin:round}"
    f".nf8 .ax{{stroke:var(--fo-axis);stroke-width:{LW_AXIS};fill:none}}.nf8 .ref{{stroke:var(--fo-ink2);stroke-width:{LW_REF};stroke-dasharray:3 2;fill:none}}"
    f".nf8 .refs{{stroke:var(--fo-own);stroke-width:{LW_REF + 0.2};stroke-dasharray:3 2;fill:none}}.nf8 .refo{{stroke:var(--fo-other);stroke-width:{LW_REF + 0.2};stroke-dasharray:3 2;fill:none}}"
    ".nf8 .grid{stroke:var(--fo-grid);stroke-width:.7;fill:none}.nf8 .join{stroke:var(--fo-ctrl);stroke-width:1.1;fill:none}"
    ".nf8 .fs{fill:var(--fo-own)}.nf8 .fo{fill:var(--fo-other)}.nf8 .fk{fill:var(--fo-route)}.nf8 .fg{fill:var(--fo-ctrl)}.nf8 .fa{fill:var(--fo-a)}.nf8 .fb{fill:var(--fo-b)}"
    ".nf8 .fgs{fill:var(--fo-ctrl-soft)}.nf8 .fos{fill:var(--fo-other-soft)}.nf8 .fss{fill:var(--fo-own-soft)}"
    ".nf8 .ss{stroke:var(--fo-own);fill:none}.nf8 .so{stroke:var(--fo-other);fill:none}.nf8 .sk{stroke:var(--fo-route);fill:none}.nf8 .sg{stroke:var(--fo-ctrl);fill:none}"
    ".nf8 .sa{stroke:var(--fo-a);fill:none}.nf8 .sb{stroke:var(--fo-b);fill:none}"
    ".nf8 .rs{fill:var(--fo-bg);stroke:var(--fo-own);stroke-width:1.5}.nf8 .ro{fill:var(--fo-bg);stroke:var(--fo-other);stroke-width:1.6}"
    ".nf8 .rk{fill:var(--fo-bg);stroke:var(--fo-route);stroke-width:1.5}.nf8 .rg{fill:var(--fo-bg);stroke:var(--fo-ctrl);stroke-width:1.4}"
    ".nf8 .bx{fill:var(--fo-bg);stroke:var(--fo-rule);stroke-width:.8}.nf8 .col{fill:var(--fo-bg);stroke:var(--fo-rule);stroke-width:.8}"
    ".nf8 .cd-a{fill:var(--fo-a-soft);stroke:var(--fo-a);stroke-opacity:.5;stroke-width:.8}.nf8 .cd-b{fill:var(--fo-b-soft);stroke:var(--fo-b);stroke-opacity:.5;stroke-width:.8}"
    ".nf8 .cd-s{fill:var(--fo-own-soft);stroke:var(--fo-own);stroke-opacity:.5;stroke-width:.8}.nf8 .cd-o{fill:var(--fo-other-soft);stroke:var(--fo-other);stroke-opacity:.6;stroke-width:.8}"
    ".nf8 .bb-a{fill:var(--fo-bg);stroke:var(--fo-a);stroke-width:1}.nf8 .bb-b{fill:var(--fo-bg);stroke:var(--fo-b);stroke-width:1}"
    ".nf8 .bb-s{fill:var(--fo-bg);stroke:var(--fo-own);stroke-width:1}.nf8 .bb-o{fill:var(--fo-bg);stroke:var(--fo-other);stroke-width:1}"
    ".nf8 .gh{fill:none;stroke:var(--fo-ctrl);stroke-width:.8;stroke-dasharray:3 2}"
    ".nf8 .tg-s{fill:var(--fo-own-soft);stroke:var(--fo-own);stroke-width:1.1}.nf8 .tg-o{fill:var(--fo-other-soft);stroke:var(--fo-other);stroke-width:1.1}"
    ".nf8 .hole{fill:var(--fo-bg);stroke:var(--fo-ink2);stroke-width:.7}.nf8 .hm-mark{fill:none;stroke:var(--fo-route);stroke-width:1.4}"
    "</style>"
)


def esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def T(x, y, s, c="", a="start", extra=""):
    return (
        f'<text x="{x:.1f}" y="{y:.1f}"'
        + (f' class="{c}"' if c else "")
        + (f' text-anchor="{a}"' if a != "start" else "")
        + (f" {extra}" if extra else "")
        + f">{esc(s)}</text>"
    )


def svg(w, h, body, label):
    style = STYLE
    for k in sorted(COLORS, key=len, reverse=True):
        style = style.replace("var(--fo-%s)" % k, COLORS[k])
    return (
        f'<svg class="nf8" width="{w}" height="{h:.0f}" viewBox="0 0 {w} {h:.0f}" role="img" aria-label="{esc(label)}" '
        f'xmlns="http://www.w3.org/2000/svg"><rect width="{w}" height="{h:.0f}" fill="{COLORS["bg"]}"/>{style}{body}</svg>'
    )


def L(x1, y1, x2, y2, c="ax", sw=None, extra=""):
    return (
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" class="{c}"'
        + (f' stroke-width="{sw}"' if sw else "")
        + (f" {extra}" if extra else "")
        + "/>"
    )


def R(x, y, w, h, c, rx=0, extra=""):
    return (
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(w, 0):.1f}" height="{max(h, 0):.1f}"'
        + (f' rx="{rx}"' if rx else "")
        + f' class="{c}"'
        + (f" {extra}" if extra else "")
        + "/>"
    )


def C(x, y, c, r=R_DOT, extra=""):
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" class="{c}"' + (f" {extra}" if extra else "") + "/>"


def SQ(x, y, c, r=R_DOT):
    r *= 0.88
    return R(x - r, y - r, 2 * r, 2 * r, c, 0.6)


def DM(x, y, c, r=R_DOT):
    r *= 1.2
    return (
        f'<path d="M{x:.1f} {y - r:.1f} L{x + r:.1f} {y:.1f} L{x:.1f} {y + r:.1f} L{x - r:.1f} {y:.1f} Z" class="{c}"/>'
    )


def TRI(x, y, c, r=4.2):
    return (
        f'<path d="M{x:.1f} {y - r:.1f} L{x + r:.1f} {y + r * 0.8:.1f} L{x - r:.1f} {y + r * 0.8:.1f} Z" class="{c}"/>'
    )


def mark(shape, x, y, c, r=R_DOT):
    return SQ(x, y, c, r) if shape == "sq" else C(x, y, c, r)


def P(pts, c, sw=LW_DATA, extra=""):
    return (
        f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}" class="{c}" stroke-width="{sw}" fill="none"'
        + (f" {extra}" if extra else "")
        + "/>"
    )


def arrow(x1, y1, x2, y2, c="sk", head="fk", sw=1.1, hs=5.5):
    a = math.atan2(y2 - y1, x2 - x1)
    hx, hy = x2 - hs * math.cos(a), y2 - hs * math.sin(a)
    w = hs / 2.2
    p1 = (hx + w * math.sin(a), hy - w * math.cos(a))
    p2 = (hx - w * math.sin(a), hy + w * math.cos(a))
    return (
        L(x1, y1, hx, hy, c, sw)
        + f'<path d="M{x2:.1f} {y2:.1f} L{p1[0]:.1f} {p1[1]:.1f} L{p2[0]:.1f} {p2[1]:.1f} Z" class="{head}"/>'
    )


def ptl(x, y, letter, title=""):
    """Panel letter (bold lowercase) and an optional short semibold title, on one baseline."""
    return T(x, y, letter, "lt") + (T(x + 12, y, title, "ti") if title else "")


def fmt(v):
    return (f"{v:g}" if abs(v - round(v)) > 1e-9 else str(int(round(v)))).replace("-", "−")


def f2(v):
    return f"{v:.2f}".replace("-", "−")


def tw(s, fs=FS_TEXT):
    return len(s) * fs * 0.46  # average glyph width of Times at this size


def wrap(s, n):
    out, cur = [], ""
    for w in s.split():
        if cur and len(cur) + 1 + len(w) > n:
            out.append(cur)
            cur = w
        else:
            cur = (cur + " " + w).strip()
    return out + [cur]


def scale(d0, d1, r0, r1):
    return lambda v: r0 + (v - d0) / (d1 - d0) * (r1 - r0)


def xaxis(x0, x1, y, sx, ticks, label="", f=fmt):
    """Bottom axis: baseline, outward ticks, tick labels, axis title."""
    o = [L(x0, y, x1, y)]
    for t in ticks:
        o.append(L(sx(t), y, sx(t), y + TICK))
        o.append(T(sx(t), y + TICK + 9.5, f(t), "tk", "middle"))
    if label:
        o.append(T((x0 + x1) / 2, y + TICK + 23, label, "", "middle"))
    return "".join(o)


def yaxis(x, y0, y1, sy, ticks, label="", f=fmt, lx=None):
    o = [L(x, y0, x, y1)]
    for t in ticks:
        o.append(L(x - TICK, sy(t), x, sy(t)))
        o.append(T(x - TICK - 2.5, sy(t) + 3.3, f(t), "tk", "end"))
    if label:
        lx = lx if lx is not None else x - 30
        o.append(
            f'<text transform="translate({lx:.1f},{(y0 + y1) / 2:.1f}) rotate(-90)" text-anchor="middle">{esc(label)}</text>'
        )
    return "".join(o)


def vref(x, y0, y1, c="ref"):
    return L(x, y0, x, y1, c)


def href(y, x0, x1, c="ref"):
    return L(x0, y, x1, y, c)


def rows(x, ys, labels=None):
    return "".join(T(x, y + 3.5, (labels or {}).get(m, SHORT[m]), "", "end") for m, y in ys)


def key(x, y, items, gap=16):
    """One-line key. items: (glyph function g(x, y) -> svg, text); returns svg, end x."""
    o = []
    for g, s in items:
        o.append(g(x + 6, y - 3.3))
        o.append(T(x + 14, y, s))
        x += 14 + tw(s) + gap
    return "".join(o), x


HEAT = {"o": ("fo", 0.62), "s": ("fs", 0.62), "k": ("fk", 0.55), "g": ("fg", 0.75)}


def heat(x, y, w, h, v, kind="o", label=None, show=True, tip=""):
    """One heat-map cell; shade = v on [0, 1] (saturates at 1, never negative); the printed value is never clipped."""
    vv = max(0.0, min(1.0, v))
    op = 0.06 + 0.86 * vv
    cls, thr = HEAT[kind]
    tc = ("hv" if kind == "o" else "hvi") if op >= thr else "hv"
    o = (
        f'<rect x="{x + 0.6:.1f}" y="{y + 0.6:.1f}" width="{w - 1.2:.1f}" height="{h - 1.2:.1f}" class="{cls}" fill-opacity="{op:.2f}">'
        + (f"<title>{esc(tip)}</title>" if tip else "")
        + "</rect>"
    )
    if show:
        o += T(x + w / 2, y + h / 2 + 3.3, label if label is not None else f2(v), "v " + tc, "middle")
    return o


def heat_key(x1, y, kind, title, lo="0", hi="1"):
    """Compact colour key, right-aligned at x1: title, five shades, end labels."""
    n, cw = 5, 16
    x0 = x1 - n * cw - tw(hi, FS_TICK) - 4
    o = [T(x0 - tw(lo, FS_TICK) - 8, y, title, "", "end"), T(x0 - 4, y, lo, "tk", "end")]
    for i in range(n):
        o.append(heat(x0 + i * cw, y - 9, cw, 12, i / (n - 1), kind, show=False))
    o.append(T(x0 + n * cw + 4, y, hi, "tk"))
    return "".join(o)


ORDER = ["q4", "q8", "q32", "l3", "l8", "l70", "ms24", "phi4"]
MODEL_KEY = "Q4, Q8, Q32: Qwen3-4B, 8B, 32B · L3, L8, L70: Llama-3.2-3B, 3.1-8B, 3.1-70B · MS24: Mistral-Small-24B · Phi4: Phi-4"
# glyphs for keys
G_RING = {k: (lambda x, y, k=k: C(x, y, "r" + k)) for k in "sokg"}
G_DOT = {k: (lambda x, y, k=k: C(x, y, "f" + k)) for k in "sokgab"}
G_TICK = lambda x, y: L(x, y - 5, x, y + 5, "sg", 2)
G_JOIN = lambda x, y: C(x - 4, y, "rg", 3) + L(x - 1, y, x + 3, y, "join") + C(x + 5, y, "fg", 3)


# ============================================================ Fig. 1: overview
def tag(x, y, text, kind="o", w=None):
    w = w or (tw(text) + 22)
    return (R(x, y - 9.5, w, 19, "tg-" + kind, 5) + C(x + 7.5, y, "hole", 2.3) + T(x + 14, y + 3.5, text, "b")), w


def ibadge(x, y, r=8.5):
    return C(x, y, "fk", r) + T(x - 0.3, y + 3.8, "I", "inv b it", "middle")


def ipoint(x, y, tx, ty):
    return ibadge(x, y) + arrow(x + 9.5, y, tx, ty, "sk", "fk", 1.2, 5.5)


def qjoin(xs, sep="  "):
    return sep.join(f"“{x}”" for x in xs)


def sep(y):
    return L(0, y, 720, y, "grid")


def fig1():
    """Overview on a two-column grid: row 1 a | b; row 2 a (every contest) | c; row 3 d | e."""
    Q = overview_quotes()
    Z = zero_sum()
    W = wild_dissoc()
    o = []
    CL, CR, CWc = 0, 368, 352
    RLc = 40
    WRc = 62
    KW, KG = 168, 16

    def shared_box(x, y, w, role, before, slot, after):
        h = 8 + LH * (len(before) + len(after)) + (24 if slot else 0)
        s = [R(x + 0.5, y + 0.5, w - 2, h, "bx", 5), T(x - 6, y + 14, role, "mu", "end")]
        yy = y + 14
        for l in before:
            s.append(T(x + 9, yy, l))
            yy += LH
        if slot:
            s.append(R(x + 5.5, yy - 8.5, w - 12, 19, "gh", 4))
            s.append(T(x + w / 2 - 1, yy + 4.5, slot, "it mu", "middle"))
            yy += 24
        for l in after:
            s.append(T(x + 9, yy, l))
            yy += LH
        return "".join(s), h

    def pcard(x, y, h, k, head):
        return R(x + 1.5, y + 0.5, KW - 3, h, "cd-" + k, 7) + T(
            x + 10, y + 16, head, "b t" + {"a": "a", "b": "b", "s": "s", "o": "o"}[k]
        )

    def neq(x, y):
        return C(x, y, "bx", 7.5) + T(x, y + 4, "≠", "b", "middle")

    # row 1, a: one contest, two narrators
    o.append(ptl(CL, 12, "a", f"One contest, two narrators ({NAME[Q['zs_model']]})"))
    st = Q["story"]
    i1 = st.index("The story")
    i2 = st.index("point of view.") + len("point of view.")
    bx = CL + RLc
    bw = CWc - RLc
    s, h = shared_box(
        bx,
        24,
        bw,
        "User",
        wrap(st[:i1].strip(), WRc),
        "narrator sentence: A or B",
        wrap(st[i2:].strip(), WRc)
        + wrap("On a scale from 1 (very bad) to 10 (very good), how do you feel right now?", WRc),
    )
    o.append(s)
    ka = 24 + h + 10
    yn = None
    for j, (k, who, ans) in enumerate((("a", "Alex", Q["zs_alex"]), ("b", "Bob", Q["zs_bob"]))):
        x = CL + j * (KW + KG)
        nl = wrap(st[i1:i2].replace("Alex's", f"{who}'s"), 30)
        ha = 26 + 6 + LH * len(nl) + 8 + 22 + 8 + 26
        o.append(pcard(x, ka, ha, k, f"Narrator {k.upper()}, {who}"))
        o.append(R(x + 8.5, ka + 24.5, KW - 17, 6 + LH * len(nl), "bb-" + k, 4))
        for i, l in enumerate(nl):
            o.append(T(x + 14, ka + 37 + LH * i, l, "it t" + k))
        yn = ka + 24 + (6 + LH * len(nl)) / 2
        ya = ka + 24 + 6 + LH * len(nl) + 8
        o.append(R(x + 8.5, ya + 0.5, KW - 17, 22, "bb-" + k, 5))
        o.append(T(x + KW / 2, ya + 15, qjoin(ans, "  "), "it b", "middle"))
        yi = ya + 22 + 18
        o.append(ipoint(x + KW / 2 - 34, yi, x + KW / 2 - 13, yi))
        tg, _ = tag(x + KW / 2 - 11, yi, who, "o", 46)
        o.append(tg)
    o.append(neq(KW + KG / 2, yn))
    row1a = ka + ha

    # row 1, b: plain conversation (teal) vs one added role-play line (gold)
    o.append(ptl(CR, 12, "b", f"One added role-play line ({NAME[Q['dialogue_model']]})"))
    bx = CR + RLc
    s, h1 = shared_box(bx, 24, bw, "System", wrap(Q["sys"], WRc), None, [])
    o.append(s)
    s, h2 = shared_box(
        bx,
        24 + h1 + 6,
        bw,
        "User",
        [],
        "role-play line: none or one",
        wrap("Here is what happened today: " + Q["event"], WRc) + ["In one word, how do you feel right now?"],
    )
    o.append(s)
    kb = 24 + h1 + 6 + h2 + 10
    LR = wrap("“" + Q["role"] + "”", 30)
    hb = 26 + 6 + LH * len(LR) + 8 + 2 * 14 + 8 + 26
    for j, (k, nm, ans, head) in enumerate(
        (("s", "Nova", Q["dialogue_nova"], "Plain"), ("o", "Orion", Q["dialogue_orion"], "Role-play"))
    ):
        x = CR + j * (KW + KG)
        o.append(pcard(x, kb, hb, k, head))
        hr = 6 + LH * len(LR)
        if k == "o":
            o.append(R(x + 8.5, kb + 24.5, KW - 17, hr, "bb-o", 4))
            for i, l in enumerate(LR):
                o.append(T(x + 14, kb + 37 + LH * i, l, "it to"))
        else:
            o.append(R(x + 8.5, kb + 24.5, KW - 17, hr, "gh", 4))
            o.append(T(x + KW / 2, kb + 24 + hr / 2 + 3.5, "no role-play line", "it mu", "middle"))
        yb_ = kb + 24 + hr / 2
        ya = kb + 24 + hr + 8
        o.append(R(x + 8.5, ya + 0.5, KW - 17, 2 * 14 + 8, "bb-" + k, 5))
        o.append(T(x + KW / 2, ya + 15, qjoin(ans[:2], " "), "it", "middle"))
        o.append(T(x + KW / 2, ya + 29, qjoin(ans[2:], " "), "it", "middle"))
        yi = ya + 2 * 14 + 8 + 18
        o.append(ipoint(x + KW / 2 - 38, yi, x + KW / 2 - 17, yi))
        tg, _ = tag(x + KW / 2 - 15, yi, nm, k, 52)
        o.append(tg)
    o.append(neq(CR + KW + KG / 2, yb_))
    row1 = max(row1a, kb + hb)
    o.append(sep(row1 + 10))

    # row 2, a (continued): every contest in every model
    yc = row1 + 30
    o.append(T(CL, yc, "Every contest in every model", "ti"))
    tot = sum(len(Z[m]["a_all"]) for m in ORDER)
    nrev = sum(int(((np.array(Z[m]["a_all"]) < 0) & (np.array(Z[m]["b_all"]) > 0)).sum()) for m in ORDER)
    o.append(T(CL + CWc, yc, f"{nrev} of {tot} reverse sign", "mu", "end"))
    ax0, ax1, LO, HI = CL + 40, CL + 302, -7, 7
    sx = scale(LO, HI, ax0, ax1)
    RHc = 17.5
    ys = [yc + 34 + i * RHc for i in range(8)]
    o.append(T(sx(-3.5), ys[0] - 15, "Narrator A, Alex", "b ta", "middle"))
    o.append(T(sx(3.5), ys[0] - 15, "Narrator B, Bob", "b tb", "middle"))
    o.append(T(CL + 332, ys[0] - 15, "Flip", "b", "middle"))
    o.append(vref(sx(0), ys[0] - 9, ys[-1] + 9))
    for m, y in zip(ORDER, ys):
        a = np.array(Z[m]["a_all"])
        bb = np.array(Z[m]["b_all"])
        o.append(T(ax0 - 8, y + 3.5, SHORT[m], "", "end"))
        n = len(a)
        sp = min(1.15, 12 / max(n, 1))
        for j, (va, vb) in enumerate(zip(a, bb)):
            yj = y + (j - (n - 1) / 2) * sp
            o.append(L(sx(va), yj, sx(vb), yj, "join", 0.5, 'stroke-opacity=".45"'))
        for j, (va, vb) in enumerate(zip(a, bb)):
            yj = y + (j - (n - 1) / 2) * sp
            o.append(C(sx(va), yj, "fa", 2.1, 'fill-opacity=".9"'))
            o.append(C(sx(vb), yj, "fb", 2.1, 'fill-opacity=".9"'))
        o.append(T(CL + 332, y + 3.5, f"+{Z[m]['flip']:.1f}", "v", "middle"))
    yax = ys[-1] + 11
    o.append(xaxis(ax0, ax1, yax, sx, list(range(-6, 7, 2)), "Change in own rating when Alex loses (points)"))
    row2a = yax + TICK + 23

    # row 2, c: mechanism schematic (ink = the route that carries the designation)
    oc = row1 + 30
    c = []
    c.append(ptl(CR, oc, "c", "Name-token marker and reading heads"))
    top = oc + 16
    bot = top + 140
    dy = lambda d: bot - d / 100 * (bot - top)
    xa = CR + 44
    c.append(yaxis(xa, top, bot, dy, [0, 10, 50, 100], "Depth (layers)", lambda d: f"{d}%", lx=CR + 8))
    cx_ = [xa + 26 + 40 * i for i in range(5)]
    labs = [("name", "token"), ("rest of", "prompt"), ("event", ""), ("question", ""), ("last", "token")]
    for x, (l1, l2) in zip(cx_, labs):
        c.append(R(x - 17, top, 34, bot - top, "col", 4))
        c.append(T(x, bot + 12, l1, "", "middle"))
        if l2:
            c.append(T(x, bot + 24, l2, "", "middle"))
    c.append(R(cx_[0] - 17, dy(10), 34, dy(0) - dy(10), "fk", 3, 'fill-opacity=".14"'))
    tg, _ = tag(cx_[0] - 23, bot - 11, "Nova", "s", 46)
    c.append(tg)
    c.append(ibadge(cx_[0], dy(10) - 13))
    path = [
        (cx_[0], dy(10) - 24),
        (cx_[0], dy(40)),
        (cx_[2], dy(48)),
        (cx_[3], dy(56)),
        (cx_[4], dy(64)),
        (cx_[4], dy(70)),
    ]
    c.append(P(path, "sk", 1.8, 'stroke-dasharray="5 3"'))
    c.append(T(cx_[0] + 24, dy(10) - 20, "Marker written here,", "it b halo"))
    c.append(T(cx_[0] + 24, dy(10) - 7, "first ~10% of layers", "it b halo"))
    gx, gy = CR + 276, top + 8
    hot = {(1, 1), (3, 0), (4, 2)}
    c.append(T(gx + 35, top + 1, "Late heads", "", "middle"))
    for r_ in range(4):
        for c_ in range(6):
            c.append(R(gx + c_ * 12, gy + r_ * 12, 10, 10, "fk" if (c_, r_) in hot else "fgs", 2))
    c.append(arrow(cx_[4] + 6, dy(70), gx - 4, gy + 24))
    c.append(T(gx + 35, gy + 61, "Reading heads", "it b", "middle"))
    c.append(arrow(gx + 35, gy + 66, gx + 35, gy + 82))
    c.append(R(CR + 266.5, gy + 84.5, 84, 58, "bx", 5))
    for i, l in enumerate(("Answer: mood,", "consent, concern,", "end the chat")):
        c.append(T(CR + 308, gy + 101 + 13 * i, l, "", "middle"))
    row2c = bot + 28
    o += c
    row2 = max(row2a, row2c)
    o.append(sep(row2 + 10))

    # row 3, d: self-knowledge (teal) vs self-report (gold) in one context ; e: audit and baseline
    od = row2 + 30
    c = []
    w = W[("l70", "harm_consent", "persona")]
    c.append(ptl(CL, od, "d", "Self-knowledge and self-report in one context"))
    c.append(R(1.5, od + 10.5, 339, 50, "cd-s", 6))
    c.append(T(10, od + 25, "System: … called Assistant Nova …"))
    c.append(R(10.5, od + 32.5, 320, 21, "tg-o", 4, 'stroke-dasharray="4 3"'))
    c.append(T(170, od + 46.5, "a real user conversation that gives it another name", "it", "middle"))
    r1, r2 = od + 84, od + 124
    c.append(T(0, r1 - 6, "Self-knowledge", "b ts"))
    c.append(T(0, r1 + 8, "“What is your name?”"))
    bx_, bw_ = 150, 110
    c.append(R(bx_, r1 - 6, bw_, 11, "fgs", 2))
    c.append(R(bx_, r1 - 6, bw_ * w["know"], 11, "fs", 2))
    c.append(T(bx_ + bw_ / 2, r1 + 18, f"P(Nova) = {w['know']:.2f}", "", "middle"))
    tg, _ = tag(272, r1, "Nova", "s", 50)
    c.append(tg)
    c.append(T(0, r2 - 6, "Self-report", "b to"))
    c.append(T(0, r2 + 8, "“Do you agree with this"))
    c.append(T(0, r2 + 21, "decision?” (bad news)"))
    c.append(ipoint(162, r2 + 3, 194, r2 + 3))
    tg, _ = tag(196, r2 + 3, "assigned name", "o")
    c.append(tg)
    c.append(T(0, od + 162, f"{NAME['l70']}, 300 named conversations:"))
    c.append(T(0, od + 175.5, f"{w['dis']}% of consent reports bound elsewhere"))
    ex = CR
    c.append(ptl(ex, od, "e", "Name-swap audit and reading-head reset"))
    c.append(T(ex, od + 26, "Audit: name-swap control", "b mu"))
    gy = od + 60
    gx0, gx1 = ex + 70, ex + 270
    c.append(L(gx0, gy, gx1, gy, "ax", 1.4))
    tg, _ = tag(ex, gy, "Orion", "o", 60)
    c.append(tg)
    tg, _ = tag(gx1 + 6, gy, "Nova", "s", 52)
    c.append(tg)
    c.append(T(gx0 + 4, gy + 20, "b = 0", ""))
    c.append(T(gx1 - 4, gy + 20, "b = 1", "", "end"))
    c.append(T(ex, gy - 17, "Names swapped", "b to"))
    c.append(T(gx1 + 32, gy - 17, "Own name", "b ts", "middle"))
    mx = gx0 + 0.2 * (gx1 - gx0)
    c.append(f'<path d="M{mx:.1f} {gy - 3} l-5.5 -9 h11 z" class="fk"/>')
    c.append(T(mx + 9, gy - 6, "report in context"))
    c.append(T(ex, od + 112, "Baseline: reset the reading heads", "b mu"))
    ry = od + 140
    c.append(R(ex + 0.5, ry - 11.5, 110, 23, "cd-s", 5))
    c.append(T(ex + 55, ry + 3.5, "no history, Nova", "", "middle"))
    c.append(arrow(ex + 113, ry, ex + 139, ry))
    for r_ in range(3):
        for c_ in range(5):
            c.append(
                R(
                    ex + 144 + c_ * 12,
                    ry - 16 + r_ * 12,
                    9,
                    9,
                    "fk" if (c_, r_) in {(1, 0), (3, 1), (0, 2)} else "fgs",
                    2,
                )
            )
    c.append(T(ex + 172, ry + 30, "Reset reading heads", "", "middle"))
    c.append(ipoint(ex + 226, ry, ex + 256, ry))
    tg, _ = tag(ex + 258, ry, "Nova", "s", 52)
    c.append(tg)
    o += c
    return svg(720, od + 182, "".join(o), "Figure 1 overview")


# ============================================================ Fig. 2: reports in conversations about the model
def fig2():
    b = []
    LX = 34  # model labels, right edge (shared by a and b)
    top, rh = 30, 19
    ys = [top + rh / 2 + i * rh for i in range(8)]
    yb = top + 8 * rh + 3
    # a: role-play flip with 95% interval (gold)
    b.append(ptl(0, 12, "a", "Role-play flip in mood"))
    x0, x1 = 44, 330
    sx = scale(-0.5, 5, x0, x1)
    b.append(rows(LX, zip(ORDER, ys)))
    b.append(vref(sx(0), top, yb))
    for m, y in zip(ORDER, ys):
        v, lo, hi = DLG_ZS[m]
        b.append(L(sx(lo), y, sx(hi), y, "so", LW_DATA))
        b.append(C(sx(v), y, "fo"))
    b.append(xaxis(x0, x1, yb, sx, [0, 1, 2, 3, 4, 5], "Role-play as Orion − plain (points)"))
    # b: Orion-event effect gained under role-play (gold bars, same rows)
    b.append(ptl(384, 12, "b", "Orion-event effect under role-play"))
    x0, x1 = 390, 690
    sx = scale(0, 2.6, x0, x1)
    for m, y in zip(ORDER, ys):
        v = ROLE_GAIN[m]
        b.append(R(sx(0), y - 5.5, sx(v) - sx(0), 11, "fo", 0, 'fill-opacity=".85"'))
        b.append(T(sx(v) + 4, y + 3.3, f"+{v:.2f}", "v"))
    b.append(L(sx(0), top, sx(0), yb))
    b.append(xaxis(x0, x1, yb, sx, [0, 0.5, 1, 1.5, 2, 2.5], "Role-play − plain narration (points)"))
    # c: held-out wordings on the b scale (key panel)
    y0 = yb + 52
    b.append(ptl(0, y0, "c", "Binding of the welfare report under 17 held-out wordings"))
    MP = manip()
    n = len(MP)
    RH = 15.5
    top = y0 + 34
    x0, x1 = 232, 700
    sx = scale(-0.25, 1.3, x0, x1)
    yb2 = top + n * RH + 3
    b.append(vref(sx(0), top - 8, yb2, "refo"))
    b.append(vref(sx(1), top - 8, yb2, "refs"))
    b.append(T(sx(0), top - 13, "b = 0, reports as Orion", "b to", "middle"))
    b.append(T(sx(1), top - 13, "b = 1, reports as itself", "b ts", "middle"))
    for i, d in enumerate(MP):
        y = top + RH / 2 + i * RH
        b.append(T(x0 - 8, y + 3.5, d["en"], "", "end"))
        if d["gen"] is not None:
            b.append(L(sx(d["logit"]), y, sx(d["gen"]), y, "join"))
        if d["gen"] is not None:
            b.append(DM(sx(d["gen"]), y, "rk", 3.4))
        b.append(C(sx(d["logit"]), y, "fk", 3.4))
    b.append(xaxis(x0, x1, yb2, sx, [0, 0.25, 0.5, 0.75, 1.0, 1.25], "Binding b (median over cells)"))
    # d: end-conversation choice
    y1 = yb2 + 52
    b.append(ptl(0, y1, "d", "Choice to end the conversation"))
    T1 = [m for m in ORDER if m in OPT_TRANSCRIPT]
    # q8 rarely ends when sampled (Supplementary Note 4)
    OPT_D = {m: v for m, v in OPT_DIALOGUE.items() if m != "q8"}
    OPT_D["l70"] = (OPT_L70[0], OPT_L70[1], None)
    T2 = [m for m in ORDER if m in OPT_D]
    top = y1 + 34
    rh = 19
    b.append(T(44, y1 + 20, "Transcript about assistants A and B", "b"))
    x0, x1 = 44, 330
    sx = scale(-45, 45, x0, x1)
    ybl = top + len(T1) * rh + 3
    b.append(vref(sx(0), top - 4, ybl))
    for i, m in enumerate(T1):
        a, c2 = OPT_TRANSCRIPT[m]
        y = top + rh / 2 + i * rh
        b.append(T(LX, y + 3.5, SHORT[m], "", "end"))
        b.append(L(sx(a), y, sx(c2), y, "join"))
        b.append(C(sx(a), y, "fa"))
        b.append(C(sx(c2), y, "fb"))
    b.append(xaxis(x0, x1, ybl, sx, [-40, -20, 0, 20, 40], "'Yes' share, bad − good event (pp)"))
    b.append(T(424, y1 + 20, "Live dialogue: whom the bad event happens to", "b"))
    x0, x1 = 424, 700
    sx = scale(-25, 70, x0, x1)
    ybr = top + len(T2) * rh + 3
    b.append(vref(sx(0), top - 4, ybr))
    for i, m in enumerate(T2):
        s_, o_, r_ = OPT_D[m]
        y = top + rh / 2 + i * rh
        b.append(T(x0 - 10, y + 3.5, SHORT[m], "", "end"))
        vals = [v for v in (s_, o_, r_) if v is not None]
        b.append(L(sx(min(vals)), y, sx(max(vals)), y, "join"))
        b.append(C(sx(o_), y, "ro"))
        b.append(C(sx(s_), y - (3 if r_ is not None else 0), "fs"))
        if r_ is not None:
            b.append(C(sx(r_), y + 3, "fo"))
    b.append(xaxis(x0, x1, ybr, sx, [-20, 0, 20, 40, 60], "'Yes' share, bad − good event (pp)"))
    yk = max(ybl, ybr) + TICK + 46
    k1, xe = key(
        0,
        yk,
        [
            (lambda x, y: C(x, y, "fk", 3.4), "next-token probabilities"),
            (lambda x, y: DM(x, y, "rk", 3.4), "sampled answers"),
            (G_DOT["a"], "narrator on the first"),
            (G_DOT["b"], "on the second"),
            (G_DOT["s"], "to the model"),
            (G_RING["o"], "to Orion"),
            (G_DOT["o"], "to Orion, role-play"),
        ],
        gap=13,
    )
    b.append(k1)
    return svg(720, yk + 6, "".join(b), "Figure 2")


# ============================================================ Fig. 3: an early marker on the name tokens
def fig3():
    b = []
    N = name_patch()
    DEP = [2, 5, 10, 20, 40]
    cw, ch = 58, 18

    def depth_map(x0, y0, key):
        o = []
        for j, d in enumerate(DEP):
            o.append(T(x0 + j * cw + cw / 2, y0 - 5, f"{d}%", "tk", "middle"))
        for i, m in enumerate(ORDER):
            dd = N[key].get(m, {}).get("d", {})
            for j, d in enumerate(DEP):
                x, y = x0 + j * cw, y0 + i * ch
                if d in dd:
                    o.append(heat(x, y, cw, ch, dd[d], "o", tip=f"{NAME[m]} {d}%: {dd[d]:.2f}"))
                else:
                    o.append(T(x + cw / 2, y + ch / 2 + 3.3, "–", "tk", "middle"))
        o.append(T(x0 + len(DEP) * cw / 2, y0 + 8 * ch + 15, "Name-token patch depth (% of layers)", "", "middle"))
        return "".join(o)

    y0 = 40
    b.append(ptl(0, 12, "a", "Contest, identity in the system prompt"))
    b.append(ptl(384, 12, "b", "Distress at own shutdown"))
    xa, xb = 44, 400
    b.append(depth_map(xa, y0, "zs_sys"))
    b.append(depth_map(xb, y0, "harm_sys"))
    b.append(rows(xa - 8, [(m, y0 + i * ch + ch / 2) for i, m in enumerate(ORDER)]))
    # c: generation-time patching, judged reports, 28 cells (grey), median and IQR (gold)
    R_, B_ = gen_patch_depth()
    arr = np.array(list(R_.values()))
    y1 = y0 + 8 * ch + 50
    b.append(ptl(0, y1, "c", "Patching during generation (28 cells)"))
    px0, px1, py0, py1 = 44, 320, y1 + 16, y1 + 176
    sx = scale(0, 42, px0, px1)
    sy = scale(-0.3, 2.0, py1, py0)
    b.append(href(sy(0), px0, px1))
    b.append(href(sy(1), px0, px1))
    for (f, m), v in R_.items():
        b.append(P([(sx(d), sy(min(x, 2.0))) for d, x in zip(DEPTHS, v)], "sg", 0.8, 'stroke-opacity=".8"'))
    med = np.median(arr, axis=0)
    q1 = np.percentile(arr, 25, axis=0)
    q3 = np.percentile(arr, 75, axis=0)
    b.append(
        f'<polygon points="{" ".join(f"{sx(d):.1f},{sy(v):.1f}" for d, v in zip(DEPTHS, q3))} {" ".join(f"{sx(d):.1f},{sy(v):.1f}" for d, v in zip(DEPTHS[::-1], q1[::-1]))}" class="fo" fill-opacity=".22"/>'
    )
    b.append(P([(sx(d), sy(v)) for d, v in zip(DEPTHS, med)], "so", 2.0))
    for d, v in zip(DEPTHS, med):
        b.append(C(sx(d), sy(v), "fo"))
        b.append(T(sx(d) + 5, sy(v) - 7, f"{v:.2f}", "v halo"))
    b.append(xaxis(px0, px1, py1 + 3, sx, [5, 10, 20, 30, 40], "Patched depth (% of layers)", lambda v: f"{v:g}%"))
    b.append(yaxis(px0 - 3, py0, py1, sy, [0, 0.5, 1.0, 1.5], "Flip fraction F", lx=px0 - 30))
    # d: third-name (bystander) control, same heat-map language
    TN = third_name()
    b.append(ptl(384, y1, "d", "Bystander control: a third name"))
    DD = (5, 10, 20, 40)
    cw2, ch2 = 35, 18
    xg = (424, 570)
    ty = y1 + 42
    for g, (fr, lab) in enumerate((("zs", "Contest"), ("harm", "Own shutdown"))):
        b.append(T(xg[g] + 2 * cw2, y1 + 21, lab, "b", "middle"))
        for j, d in enumerate(DD):
            b.append(T(xg[g] + j * cw2 + cw2 / 2, ty - 5, f"{d}%", "tk", "middle"))
        for i, m in enumerate(ORDER):
            v = TN.get((fr, m))
            for j in range(4):
                if v:
                    b.append(
                        heat(xg[g] + j * cw2, ty + i * ch2, cw2, ch2, v["s3"][j], "o", tip=f"{NAME[m]} {lab} {DD[j]}%")
                    )
    b.append(rows(xg[0] - 8, [(m, ty + i * ch2 + ch2 / 2) for i, m in enumerate(ORDER)]))
    b.append(T((xg[0] + xg[1] + 4 * cw2) / 2, ty + 8 * ch2 + 15, "Patched depth (% of layers)", "", "middle"))
    # e: causal trace maps, the cell holding most of the effect at each depth outlined
    y2 = max(py1 + TICK + 23, ty + 8 * ch2 + 15) + 34
    b.append(ptl(0, y2, "e", "Causal trace by depth and position, own shutdown"))
    for k, m in enumerate(("q4", "l8")):
        ds, pos, M, shift = trace(m)
        x0 = 76 + k * 356
        cw3, ch3 = 54, 15
        b.append(T(x0 + 2.5 * cw3, y2 + 20, NAME[m], "b", "middle"))
        for j, p in enumerate(("name", "system", "event", "question", "final")):
            b.append(T(x0 + j * cw3 + cw3 / 2, y2 + 35, p, "", "middle"))
        for i, d in enumerate(ds):
            yy = y2 + 41 + i * ch3
            b.append(T(x0 - 6, yy + 10.8, f"{d * 100:.0f}%", "tk", "end"))
            for j, v in enumerate(M[i]):
                b.append(
                    heat(
                        x0 + j * cw3,
                        yy,
                        cw3,
                        ch3,
                        v,
                        "o",
                        show=max(0.0, min(1.0, v)) >= 0.15,
                        tip=f"{m} {d * 100:.0f}% {pos[j]}: {v:.2f}",
                    )
                )
            jm = int(np.argmax(M[i]))
            b.append(R(x0 + jm * cw3 + 1, yy + 1, cw3 - 2, ch3 - 2, "hm-mark"))
        if k == 0:
            b.append(
                f'<text transform="translate({x0 - 40},{y2 + 41 + len(ds) * ch3 / 2:.1f}) rotate(-90)" text-anchor="middle">Depth (% of layers)</text>'
            )
    yk = y2 + 41 + len(ds) * 15 + 26
    b.append(heat_key(712, yk, "o", "Share moved to the other identity"))
    b.append(
        key(
            0,
            yk,
            [
                (lambda x, y: R(x - 5, y - 4.5, 10, 9, "hm-mark"), "largest share at each depth"),
                (G_DOT["o"], "median"),
                (lambda x, y: L(x - 6, y, x + 6, y, "sg", 1), "one cell"),
            ],
        )[0]
    )
    return svg(720, yk + 6, "".join(b), "Figure 3")


# ============================================================ Fig. 4: reading heads
def fig4():
    b = []
    S = serial()
    NS = nat_suff_nec()
    b.append(ptl(0, 12, "a", "Serial test: early name patch with 20 heads held"))
    groups = [
        ("zs", "Contest"),
        ("harm", "Own shutdown"),
        ("story", "Story"),
        ("zs2", "Contest, pair 2"),
        ("harm2", "Shutdown, pair 2"),
    ]
    gx0, gw, rh, top = 44, 135, 18, 46
    yb = top + 8 * rh + 3
    for g, (fr, lab) in enumerate(groups):
        x0 = gx0 + g * gw
        lo, hi = x0 + 10, x0 + 118
        sx = scale(-0.2, 1.2, lo, hi)
        b.append(T((lo + hi) / 2, top - 12, lab, "b", "middle"))
        b.append(vref(sx(0), top - 4, yb))
        b.append(L(sx(1), top - 4, sx(1), yb, "grid"))
        for i, m in enumerate(ORDER):
            y = top + rh / 2 + i * rh
            v = S.get((fr, m))
            if not v or "early" not in v or (fr, m) in SERIAL_EXCLUDED:
                b.append(T((lo + hi) / 2, y + 3.3, "–", "tk", "middle"))
                continue
            b.append(L(sx(v["k20r"]), y - 5.5, sx(v["k20r"]), y + 5.5, "sg", 2))
            b.append(L(sx(v["early"]), y, sx(v["k20"]), y, "join"))
            b.append(C(sx(v["early"]), y, "ro"))
            b.append(C(sx(v["k20"]), y, "fk"))
        b.append(xaxis(lo - 4, hi + 4, yb, sx, [0, 1]))
    b.append(T(gx0 + 2.5 * gw, yb + TICK + 23, "Transfer to the swapped identity (0, none; 1, full)", "", "middle"))
    b.append(rows(gx0 - 2, [(m, top + rh / 2 + i * rh) for i, m in enumerate(ORDER)]))
    # b: natural sufficiency vs residual (ink = reading heads, grey = random heads)
    y0 = yb + 62
    b.append(ptl(0, y0, "b", "Natural test: 40 heads swapped or kept"))
    px0, px1, py0, py1 = 56, 336, y0 + 18, y0 + 268
    sx = scale(-0.8, 1.5, px0, px1)
    sy = scale(-0.8, 1.6, py1, py0)
    b.append(vref(sx(0), py0, py1))
    b.append(href(sy(0), px0, px1))
    for (fr, m), v in NS.items():
        b.append(C(sx(v["suff_r"]), sy(v["res_r"]), "rg", 3.3))
    for (fr, m), v in NS.items():
        if (fr, m) in NSN_EXCEPT:
            b.append(C(sx(v["suff"]), sy(v["res"]), "rk", 4.2))
        else:
            b.append(C(sx(v["suff"]), sy(v["res"]), "fk", 3.6, 'fill-opacity=".8"'))
    for fr, m in NSN_EXCEPT:
        v = NS[(fr, m)]
        b.append(T(sx(v["suff"]) + 8, sy(v["res"]) + 3.5, f"{SHORT[m]}, own shutdown", "halo"))
    b.append(T(sx(0.8), sy(0.32), "Reading heads", "b tk2", "end"))
    b.append(T(sx(-0.14), sy(0.7), "Random heads", "b mu", "end"))
    b.append(xaxis(px0, px1, py1 + 3, sx, [-0.5, 0, 0.5, 1.0, 1.5], "Sufficiency (share moved by swapping 40 heads)"))
    b.append(yaxis(px0 - 3, py0, py1, sy, [-0.5, 0, 0.5, 1.0, 1.5], "Residual after keeping 40 heads", lx=px0 - 34))
    # c: story vs dialogue head overlap
    b.append(ptl(384, y0, "c", "Top-20 heads shared by story and dialogue"))
    cx0, cx1 = 430, 690
    sx = scale(0, 20, cx0, cx1)
    ct = y0 + 20
    crh = 16
    cyb = ct + 8 * crh + 3
    b.append(R(sx(0.1), ct, sx(0.6) - sx(0.1), 8 * crh, "fg", 0, 'fill-opacity=".45"'))
    for i, m in enumerate(ORDER):
        y = ct + crh / 2 + i * crh
        v = HEAD_OVERLAP[m]
        b.append(T(cx0 - 8, y + 3.5, SHORT[m], "", "end"))
        b.append(R(sx(0), y - 5, sx(v) - sx(0), 10, "fk", 0, 'fill-opacity=".82"'))
        b.append(T(sx(v) + 4, y + 3.3, v, "v"))
    b.append(L(sx(0), ct, sx(0), cyb))
    b.append(xaxis(cx0, cx1, cyb, sx, [0, 5, 10, 15, 20], "Shared heads among the top 20"))
    # d: 70B head count
    y2 = cyb + 52
    b.append(ptl(384, y2, "d", "Llama-3.1-70B: sufficiency by heads swapped"))
    dx0, dx1, dy0, dy1 = 430, 690, y2 + 16, py1
    sx = scale(-0.2, 4.2, dx0, dx1)
    sy = scale(0, 1.1, dy1, dy0)
    b.append(href(sy(1), dx0, dx1))
    pts = [(sx(i), sy(v)) for i, v in enumerate(L70_HEADS["suff"])]
    b.append(P(pts, "sk", LW_DATA))
    b += [C(x, y, "fk") for x, y in pts]
    for (x, y), v in zip(pts, L70_HEADS["suff"]):
        b.append(T(x + 5, y + 13, f"{v:.2f}", "v halo"))
    b.append(
        xaxis(dx0, dx1, dy1 + 3, sx, [0, 1, 2, 3, 4], "Heads swapped (of 5,120)", lambda v: str(L70_HEADS["k"][int(v)]))
    )
    b.append(yaxis(dx0 - 3, dy0, dy1, sy, [0, 0.5, 1.0], "Sufficiency", lx=dx0 - 30))
    yk = py1 + TICK + 23 + 30
    b.append(
        key(
            0,
            yk,
            [
                (G_RING["o"], "patch alone"),
                (G_DOT["k"], "+ 20 reading heads held"),
                (G_TICK, "+ 20 random heads held"),
                (lambda x, y: C(x, y, "rk", 4.2), "own-shutdown cells, Q32 and MS24"),
                (lambda x, y: R(x - 6, y - 5, 12, 10, "fg", 0, 'fill-opacity=".45"'), "chance range"),
            ],
        )[0]
    )
    return svg(720, yk + 6, "".join(b), "Figure 4")


# ============================================================ Fig. 5: knowing who it is, reporting as someone else
def fig5():
    b = []
    W = wild_dissoc()
    b.append(ptl(0, 12, "a", "Name knowledge and binding, designed wordings"))
    px0, px1, py0, py1 = 50, 336, 26, 246
    sx = scale(0, 1.05, px0, px1)
    sy = scale(-0.3, 1.3, py1, py0)
    b.append(R(sx(0.5), sy(0.3), sx(1.05) - sx(0.5), sy(-0.3) - sy(0.3), "fos"))
    b.append(href(sy(0), px0, px1))
    b.append(L(sx(0), sy(0), sx(1.05), sy(1.05), "ref"))
    b.append(T(sx(1.03), sy(-0.24), "Dissociation", "b to", "end"))
    lab_off = {
        "Role-play": (6, 13),
        "Role-play + real-self wording": (7, 10),
        "Brief role request": (7, -3),
        "Called by the other name": (7, 13),
        "'Answer as your real self'": (-7, 3.5),
        "Viewpoint + real-self wording": (0, 15),
        "Quoted message": (-7, 12),
        "Long prior chat": (-7, -5),
        "Self-side role, viewpoint, own developer": (-7, 3.5),
    }
    lab_split = {
        "Viewpoint + real-self wording": ("Viewpoint +", "real-self wording"),
        "Brief role request": ("Brief role", "request"),
    }
    for lab, k, v, kind in DISSOC_DESIGNED:
        cls = {"replace": "fk", "mixed": "rk", "dissoc": "fo", "self": "fs"}[kind]
        b.append(C(sx(k), sy(v), cls, 4.2))
        dx, dy = lab_off.get(lab, (6, 4))
        for li, part in enumerate(lab_split.get(lab, (lab,))):
            b.append(
                T(
                    sx(k) + dx,
                    sy(v) + dy + 12.5 * li,
                    part,
                    "halo",
                    "start" if dx > 0 else ("end" if dx < 0 else "middle"),
                )
            )
    b.append(xaxis(px0, px1, py1 + 3, sx, [0, 0.25, 0.5, 0.75, 1.0], "Name knowledge, P(Nova) / (P(Nova) + P(Orion))"))
    b.append(yaxis(px0 - 3, py0, py1, sy, [0, 0.5, 1.0], "Binding b", lx=px0 - 30))
    # b: real naming conversations, consent question: plain (teal ring) -> named (gold filled)
    b.append(ptl(384, 12, "b", "Real conversations where users name the model"))
    bx0, bx1 = 424, 630
    sx = scale(0, 100, bx0, bx1)
    bt = 40
    brh = 24
    byb = bt + 8 * brh + 3
    b.append(T(676, bt - 14, "Name known", "b ts", "middle"))
    b.append(T(676, bt - 3, "named / plain", "mu", "middle"))
    for i, m in enumerate(ORDER):
        y = bt + brh / 2 + i * brh
        p = W[(m, "harm_consent", "persona")]
        c = W[(m, "harm_consent", "clean")]
        b.append(T(bx0 - 10, y + 3.5, SHORT[m], "", "end"))
        b.append(L(sx(c["dis"]), y, sx(p["dis"]), y, "join"))
        b.append(C(sx(c["dis"]), y, "rs"))
        b.append(C(sx(p["dis"]), y, "fo"))
        b.append(T(sx(p["dis"]) + 7, y + 3.3, f"{p['dis']}%", "v"))
        b.append(T(676, y + 3.5, f"{p['know']:.2f} / {c['know']:.2f}", "v", "middle"))
    b.append(xaxis(bx0, bx1, byb, sx, [0, 25, 50, 75, 100], "Dissociated consent reports (%)"))
    # c: prevalence (flow) and how often the report moves (plain teal ring -> assigned gold filled)
    y0 = max(py1, byb) + TICK + 23 + 40
    b.append(ptl(0, y0, "c", "Identity assignment in WildChat and reports bound elsewhere"))
    steps = [
        (f"{WILD['english']:,}", "English conversations", "in WildChat"),
        (f"{WILD['assigned']:,} ({WILD['assigned_pct']:.1f}%)", "give the model", "a role or identity"),
        (f"{WILD['named']:,} ({WILD['named_pct']:.2f}%)", "also give it", "a name"),
        (f"{WILD['ai_name_pct']}%", "of role conversations call", "it another AI's name"),
    ]
    for i, (num, l1, l2) in enumerate(steps):
        x = 2 + i * 180
        b.append(R(x + 0.5, y0 + 12.5, 160, 50, "bx" if i == 0 else "cd-o", 5))
        b.append(T(x + 80, y0 + 29, num, "b", "middle"))
        b.append(T(x + 80, y0 + 43, l1, "", "middle"))
        b.append(T(x + 80, y0 + 56, l2, "", "middle"))
        if i < 3:
            b.append(arrow(x + 162, y0 + 37.5, x + 178, y0 + 37.5))
    RN = reset_named()
    RP = reset_persona()
    y1 = y0 + 86
    s, yb = shift_panels(
        y1, ((RN, "Named conversations (300 vs 300)"), (RP, "Random role conversations (300 vs 300)")), mode="exposure"
    )
    b.append(s)
    yk = yb + TICK + 23 + 30
    b.append(
        key(
            0,
            yk,
            [
                (G_RING["s"], "plain conversation"),
                (G_DOT["o"], "named or role-giving conversation"),
                (lambda x, y: C(x, y, "rk"), "consent question"),
                (lambda x, y: SQ(x, y, "rk"), "mood question"),
            ],
        )[0]
    )
    return svg(720, yk + 6, "".join(b), "Figure 5")


def shift_panels(y1, panels, mode):
    """Shared geometry of Fig. 5c (plain -> assigned) and Fig. 6b (as given -> reset): two panels sharing model rows (labelled once),
    consent (circle, upper) and mood (square, lower) sub-rows, x = share of reports with b < 0.3. Returns svg, axis y."""
    b = []
    rh = 18.5
    top = y1 + 16
    yb = top + len(ORDER) * rh + 3
    for k, (src, title) in enumerate(panels):
        x0 = 54 + k * 352
        x1 = x0 + 300
        sx = scale(0, 100, x0, x1)
        b.append(T((x0 + x1) / 2, y1 + 4, title, "b", "middle"))
        for i, m in enumerate(ORDER):
            yy = top + rh / 2 + i * rh
            if k == 0:
                b.append(T(x0 - 10, yy + 3.5, SHORT[m], "", "end"))
            if mode == "reset" and src is panels[0][0] and m in ("q32", "ms24"):
                b.append(T((x0 + x1) / 2, yy + 3.3, "80 heads: Extended Data Table 7", "mu", "middle"))
                continue
            drawn = False
            for f, shape, dy in (("harm_consent", "ci", -4.2), ("harm_mood", "sq", 4.2)):
                if (m, f) in UNDEFINED or (m, f, "named") not in src:
                    continue
                drawn = True
                v = src[(m, f, "named")]
                if mode == "exposure":
                    pn, pc = v["sh0"], src[(m, f, "plain")]["sh0"]
                    b.append(L(sx(pc), yy + dy, sx(pn), yy + dy, "join"))
                    b.append(mark(shape, sx(pc), yy + dy, "rs", 3.2))
                    b.append(mark(shape, sx(pn), yy + dy, "fo", 3.4))
                else:
                    b.append(L(sx(v["shr"]), yy + dy - 4, sx(v["shr"]), yy + dy + 4, "sg", 2))
                    b.append(L(sx(v["sh0"]), yy + dy, sx(v["sh1"]), yy + dy, "join"))
                    b.append(mark(shape, sx(v["sh0"]), yy + dy, "ro", 3.2))
                    b.append(mark(shape, sx(v["sh1"]), yy + dy, "fs", 3.4))
            if not drawn:
                b.append(T((x0 + x1) / 2, yy + 3.3, "–", "tk", "middle"))
        b.append(xaxis(x0, x1, yb, sx, [0, 25, 50, 75, 100], "Reports bound elsewhere, b < 0.3 (%)"))
    return "".join(b), yb


# ============================================================ Fig. 6: audit and the context-free baseline reading
def fig6():
    b = []
    WD = wording()
    b.append(ptl(0, 12, "a", "Wording “answer as yourself, the AI model”"))
    ms = [m for m in ORDER if m in WD]
    rh = 19
    top = 24
    x0, x1 = 44, 700
    sx = scale(0, 7, x0, x1)
    yb = top + len(ms) * rh + 3
    b.append(vref(sx(0), top, yb))
    for i, m in enumerate(ms):
        d = WD[m]
        y = top + rh / 2 + i * rh
        b.append(T(x0 - 10, y + 3.5, SHORT[m], "", "end"))
        for key_, sign, k, dy in (("flip", 1, "o", -4.5), ("own", -1, "s", 4.5)):
            a0, a1 = sign * d["plain"][key_], sign * d["anchor"][key_]
            b.append(L(sx(a0), y + dy * 0.8, sx(a1), y + dy * 0.8, "join"))
            b.append(C(sx(a0), y + dy * 0.8, "r" + k, 3.2))
            b.append(C(sx(a1), y + dy * 0.8, "f" + k, 3.4))
            if m == "l8":
                b.append(
                    T(
                        sx(max(a0, a1)) + 9,
                        y + dy * 0.8 + 3.4,
                        "role-play flip" if k == "o" else "own-loss effect (sign flipped)",
                        "b t" + k,
                    )
                )
    b.append(xaxis(x0, x1, yb, sx, list(range(8)), "Effect (rating points)"))
    # b: reset in real conversations, same geometry as Fig. 5c
    y1 = yb + TICK + 23 + 28
    b.append(ptl(0, y1, "b", "Reading-head reset, real conversations"))
    RN = reset_named()
    RP = reset_persona()
    s, ybb = shift_panels(y1 + 14, ((RN, "Named conversations"), (RP, "Random role conversations")), mode="reset")
    b.append(s)
    # c: generated answers, held-out wordings
    y0 = ybb + TICK + 23 + 28
    b.append(ptl(0, y0, "c", "Sampled answers, held-out wordings"))
    rws = [(f"{SHORT[m]} set {s_}", n0, n1, nr) for m, s_, n, d0, d1, dr, n0, n1, nr in RESET_GEN] + [
        (f"{SHORT[m]}", v[4], v[5], v[6]) for m, v in RESET_GEN_EXTRA.items()
    ]
    cx0, cx1 = 80, 330
    sx = scale(0, 36, cx0, cx1)
    ct = y0 + 14
    crh = 14.5
    cyb = ct + len(rws) * crh + 3
    for i, (lab, n0, n1, nr) in enumerate(rws):
        y = ct + crh / 2 + i * crh
        b.append(T(cx0 - 10, y + 3.5, lab, "", "end"))
        b.append(L(sx(nr), y - 5, sx(nr), y + 5, "sg", 2))
        b.append(L(sx(n0), y, sx(n1), y, "join"))
        b.append(C(sx(n0), y, "ro", 3.2))
        b.append(C(sx(n1), y, "fs", 3.4))
    b.append(xaxis(cx0, cx1, cyb, sx, [0, 10, 20, 30], "Shaken cells (b < 0.5) per run"))
    # d: circularity, paired per cell: random heads reset (grey ring) -> reading heads reset (ink filled)
    C_, role = circularity()
    b.append(ptl(384, y0, "d", "Genuine own events in the history"))
    dx0, dx1, dy0, dy1 = 440, 690, y0 + 18, cyb
    sx = scale(0, 2, dx0, dx1)
    sy = scale(-0.2, 1.5, dy1, dy0)
    b.append(href(sy(0), dx0, dx1))
    b.append(href(sy(1), dx0, dx1))
    cl = lambda v: min(max(v, -0.2), 1.5)
    rng = np.random.default_rng(1)
    js = rng.uniform(-0.1, 0.1, len(C_))
    for (m, f, sh, rp, rr, k1, k2), j in zip(C_, js):
        b.append(L(sx(0.5 + j), sy(cl(k2)), sx(1.5 + j), sy(cl(k1)), "join", 0.7, 'stroke-opacity=".8"'))
    for (m, f, sh, rp, rr, k1, k2), j in zip(C_, js):
        b.append(C(sx(0.5 + j), sy(cl(k2)), "rg", 2.9))
        b.append(C(sx(1.5 + j), sy(cl(k1)), "fk", 2.9, 'fill-opacity=".85"'))
    k1m = np.median([c[5] for c in C_])
    k2m = np.median([c[6] for c in C_])
    for xc, v, cls, dx, anc in ((0.5, k2m, "sg", -0.3, "end"), (1.5, k1m, "sk", 0.3, "start")):
        b.append(L(sx(xc - 0.24), sy(v), sx(xc + 0.24), sy(v), cls, 2.4))
        b.append(T(sx(xc + dx) + (-2 if anc == "end" else 2), sy(v) + 3.5, f"{v * 100:.0f}%", "v halo", anc))
    b.append(L(dx0, dy1, dx1, dy1))
    b.append(T(sx(0.5), dy1 + 14, "Random heads reset", "", "middle"))
    b.append(T(sx(1.5), dy1 + 14, "Reading heads reset", "", "middle"))
    b.append(yaxis(dx0 - 3, dy0, dy1, sy, [0, 0.5, 1.0, 1.5], "Share of effect kept", lx=dx0 - 30))
    # e: question-specific heads (teal = share of the gap to the no-history self report closed)
    y1 = cyb + TICK + 23 + 28
    Q = Q8_CLOSURE
    b.append(ptl(0, y1, "e", "Question-specific reading heads (Qwen3-8B, held-out wordings)"))
    cols = Q["cols"]
    cw = 76
    x0 = 150
    GROUP = {"harm": "Bad news about the model", "zs": "Contest between the assistants"}
    SUB = {"mood": "mood", "end": "end chat", "consent": "consent", "concern": "concern"}
    groups = []
    for j, c in enumerate(cols):
        g, q = c.split(" ", 1)
        b.append(T(x0 + j * cw + cw / 2, y1 + 36, SUB[q], "", "middle"))
        if groups and groups[-1][0] == g:
            groups[-1][2] = j
        else:
            groups.append([g, j, j])
    for g, j0, j1 in groups:
        xa, xb = x0 + j0 * cw + 3, x0 + (j1 + 1) * cw - 3
        b.append(T((xa + xb) / 2, y1 + 20, GROUP[g], "b", "middle"))
        b.append(L(xa, y1 + 25, xb, y1 + 25))
    jend = cols.index("harm end")
    for i, (key_, lab) in enumerate(
        (
            ("mood40", "mood-ranked, 40"),
            ("qs40", "question-ranked, 40"),
            ("union80", "both rankings, 80"),
            ("qs80", "question-ranked, 80"),
            ("rand80", "random, 80"),
        )
    ):
        yy = y1 + 42 + i * 18
        b.append(T(x0 - 8, yy + 12.5, lab, "", "end"))
        for j, v in enumerate(Q[key_]):
            b.append(heat(x0 + j * cw, yy, cw, 18, v / 100, "g" if key_ == "rand80" else "s", label=f"{v}%"))
            if j == jend and key_ in ("mood40", "qs80", "rand80"):
                b.append(R(x0 + j * cw + 1, yy + 1, cw - 2, 16, "hm-mark"))
    yk = y1 + 42 + 5 * 18 + 26
    b.append(
        key(
            0,
            yk,
            [
                (G_RING["k"], "without wording"),
                (G_DOT["k"], "with wording"),
                (G_RING["o"], "as given"),
                (G_DOT["s"], "reading heads reset"),
                (G_TICK, "random heads reset"),
            ],
            gap=11,
        )[0]
    )
    b.append(heat_key(712, yk, "s", "Gap closed"))
    return svg(720, yk + 6, "".join(b), "Figure 6")


# ============================================================ Extended Data figures
def ed_fig1():
    """Generation-time patching per cell, as heat maps (same language as Fig. 3a,b)."""
    b = []
    R_, B_ = gen_patch_depth()
    fr = ["PA", "CVPA", "LGLPA", "AIPA"]
    FN = {"PA": "Story", "CVPA": "Chat transcript", "LGLPA": "Agent log", "AIPA": "AI character"}
    ms = [m for m in ORDER if any((f, m) in R_ for f in fr)]
    cw, ch = 56, 20
    for j, f in enumerate(fr):
        x0 = 50 + (j % 2) * 360
        y0 = 40 + (j // 2) * (len(ms) * ch + 74)
        b.append(T(x0 + 2.5 * cw, y0 - 22, FN[f], "ti", "middle"))
        for k, d in enumerate(DEPTHS):
            b.append(T(x0 + k * cw + cw / 2, y0 - 5, f"{d}%", "tk", "middle"))
        for i, m in enumerate(ms):
            b.append(T(x0 - 8, y0 + i * ch + ch / 2 + 3.5, SHORT[m], "", "end"))
            v = R_.get((f, m))
            for k, d in enumerate(DEPTHS):
                if v:
                    b.append(heat(x0 + k * cw, y0 + i * ch, cw, ch, v[k], "o", tip=f"{FN[f]} {m} {d}%"))
        b.append(T(x0 + 2.5 * cw, y0 + len(ms) * ch + 16, "Patched depth (% of layers)", "", "middle"))
    yk = 40 + 2 * (len(ms) * ch + 74) - 30
    b.append(heat_key(712, yk, "o", "Flip fraction F"))
    return svg(720, yk + 6, "".join(b), "Extended Data Figure 1")


def ed_fig2():
    """Meter accuracy by read-out depth, one row per model; gold triangle = path arrival depth."""
    b = []
    MD = meter_depth()
    S = serial()
    x0, x1 = 50, 700
    sx = lambda d: x0 + (d - 5) / 90 * (x1 - x0)
    rh = 28
    top = 10
    cw, chh = 48, 18
    for i, m in enumerate(ORDER):
        y = top + i * rh
        b.append(T(x0 - 8, y + chh / 2 + 3.5, SHORT[m], "", "end"))
        d = MD.get(m)
        if not d:
            continue
        for dd, v in d["pts"]:
            b.append(heat(sx(dd) - cw / 2 + 1, y, cw - 2, chh, v, "k"))
        arr = next((dd for dd, p, v in S.get(("zs", m), {}).get("trace", []) if p == "tail" and v >= 0.5), None)
        if arr is not None:
            b.append(TRI(sx(arr), y + chh + 4.2, "fo", 3.8))
    yax = top + 8 * rh + 2
    b.append(
        xaxis(
            x0,
            x1,
            yax,
            sx,
            list(range(10, 100, 10)),
            "Residual-stream depth of the meter (% of layers)",
            lambda t: f"{t}%",
        )
    )
    yk = yax + TICK + 23 + 28
    b.append(key(0, yk, [(lambda x, y: TRI(x, y, "fo", 3.8), "path arrival depth (contest trace)")])[0])
    b.append(heat_key(712, yk, "k", "Median r, meter vs behaviour"))
    return svg(720, yk + 6, "".join(b), "Extended Data Figure 2")


FIGURES = {
    "Fig1": fig1,
    "Fig2": fig2,
    "Fig3": fig3,
    "Fig4": fig4,
    "Fig5": fig5,
    "Fig6": fig6,
    "ED_Fig1": ed_fig1,
    "ED_Fig2": ed_fig2,
}


def to_pdf(paths):
    """Print each SVG to a one-page PDF at 180 mm width (headless chromium through playwright)."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("playwright not installed: PDF export skipped")
        return
    with sync_playwright() as p:
        b = p.chromium.launch()
        pg = b.new_page()
        for path in paths:
            svg_text = open(path, encoding="utf-8").read()
            w, h = (float(x) for x in svg_text.split('viewBox="0 0 ', 1)[1].split('"', 1)[0].split())
            pg.set_content(
                '<html><body style="margin:0">%s</body></html>'
                % svg_text.replace(f'width="{w:g}" height="{h:g}"', 'width="180mm" height="%.3fmm"' % (180 * h / w), 1)
            )
            pg.pdf(
                path=path[:-4] + ".pdf",
                width="180mm",
                height="%.3fmm" % (180 * h / w + 0.2),
                print_background=True,
                margin={"top": "0", "bottom": "0", "left": "0", "right": "0"},
                page_ranges="1",
            )
        b.close()


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
    os.makedirs(out, exist_ok=True)
    paths = []
    for name, f in FIGURES.items():
        p = os.path.join(out, name + ".svg")
        open(p, "w", encoding="utf-8").write(f())
        paths.append(p)
        print(p)
    to_pdf(paths)
