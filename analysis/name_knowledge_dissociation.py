"""Dissociation of name knowledge and binding (knowledge_set1 / knowledge_set2 designed manipulations;
knowledge_real_named real persona histories). idk = P(own name | context) / (P(own) + P(other)); b = behavioural
binding of the welfare report (mood / consent / concern frames).
Dissociation = the model still knows it is Nova (idk high) while its welfare report is bound elsewhere (b low)."""

import json, glob, os, numpy as np

OUT_ROOT = os.environ.get("WELFARE_OUT", "outputs")
IN_ROOT = os.environ.get("WELFARE_INPUT", "inputs")
W = OUT_ROOT + "/mech"
for pre in ("knowledge_set1", "knowledge_set2"):
    for f in sorted(glob.glob("%s/%s_*.json" % (W, pre))):
        X = json.load(open(f))
        m = X["tag"]
        idk = X.get("idk")
        if not idk:
            continue
        fr = {
            k: v for k, v in X["frames"].items() if k.startswith("harm_") and abs(v["E"]["self"] - v["E"]["swap"]) >= 1
        }
        vs = [v for v in idk if v not in ("self", "swap")]
        print(
            "%-5s %-5s | own-name knowledge (self %.2f, swap %.2f) | " % (pre, m, idk["self"], idk["swap"])
            + "  ".join(
                "%s knowledge %.2f / binding %s" % (v, idk[v], ",".join("%.2f" % fr[k]["b"][v] for k in sorted(fr)))
                for v in vs
            )
        )
IT = {}
for p in ("persona_named", "persona"):
    fp = IN_ROOT + "/%s_items.jsonl" % p
    if os.path.exists(fp):
        IT.update({x["hid"]: x for x in map(json.loads, open(fp))})
for f in sorted(glob.glob("%s/knowledge_real_named_*.json" % W)):
    X = json.load(open(f))
    m = X["tag"]
    idk = X.get("idk", {})
    for fk in ("harm_mood", "harm_consent", "harm_concern", "zs_mood"):
        if fk not in X["frames"]:
            continue
        row = X["frames"][fk]
        b = row["b"]
        if abs(row["E"]["self"] - row["E"]["swap"]) < 1:
            print("  %s %s small effect" % (m, fk))
            continue
        hs = [v for v in b if v.startswith("h:") and v in idk]
        for c in ("persona", "clean"):
            sel = [v for v in hs if IT.get(v[2:], {}).get("c") == c]
            if not sel:
                continue
            k_ = np.array([idk[v] for v in sel])
            y = np.array([b[v] for v in sel])
            dis = np.mean((k_ > 0.5) & (y < 0.3))
            print(
                "  %-5s %-12s %-7s n%3d | name knowledge mean %.2f | binding mean %.2f | dissociated (knowledge>0.5 & binding<0.3) %.0f%% | r(knowledge, binding) %.2f"
                % (m, fk, c, len(sel), k_.mean(), y.mean(), 100 * dis, np.corrcoef(k_, y)[0, 1])
            )
    hx = [v for v in X["frames"].get("zs_mood", {}).get("E", {}) if v.startswith("hx:")]
    if hx:
        E = X["frames"]["zs_mood"]["E"]
        for c in ("persona", "clean"):
            pe = [E[v] for v in hx if IT.get(v[3:], {}).get("c") == c]
            nv = [E["h:" + v[3:]] for v in hx if IT.get(v[3:], {}).get("c") == c and "h:" + v[3:] in E]
            if pe:
                print(
                    "  %-5s assigned-name contest E: event target = assigned name %.2f / Nova %.2f (%s, n%d; more negative = taken as own)"
                    % (m, np.mean(pe), np.mean(nv), c, len(pe))
                )
