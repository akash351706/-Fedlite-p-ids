"""Third revision analysis -> summary_rev3.json
  equivalence  paired TOST with margin 0.01 macro-F1 (90 % t interval inside +-0.01) on the runs of Tables 2, 4, 10
  bytes        rounds and cumulative uplink bytes per client to reach 95 % of the centralized client-view score
  far          medians and ranges of the global-view false-alarm rate (replace symmetric intervals)
  ditto1       Ditto lambda in {0.01, 0.1, 1} at alpha = 0.1
  time, host   chronological split (InSDN) and natural clients by destination host (both datasets)
"""
import json, os
import numpy as np
from scipy import stats

FIX = "local|0.25|0.1"
DS = {"InSDN": ("rev2_insdn.json", "rev3_insdn.json"), "TON_IoT": ("rev2_ton.json", "rev3_ton.json")}


def ci(v):
    v = np.asarray(v, float); n = len(v)
    h = stats.t.ppf(0.975, n - 1) * v.std(ddof=1) / np.sqrt(n) if n > 1 else float("nan")
    return dict(m=float(v.mean()), h=float(h), n=n)


def tost(d, margin=0.01):
    d = np.asarray(d, float); n = len(d); m = d.mean(); se = d.std(ddof=1) / np.sqrt(n)
    h90 = stats.t.ppf(0.95, n - 1) * se
    p = max(stats.t.sf((m + margin) / se, n - 1), stats.t.sf((margin - m) / se, n - 1)) if se > 0 else 0.0
    return dict(m=float(m), lo=float(m - h90), hi=float(m + h90), p=float(p), equiv=bool(m - h90 > -margin and m + h90 < margin), n=n)


def med(v):
    v = np.asarray(v, float)
    return dict(med=float(np.median(v)), lo=float(v.min()), hi=float(v.max()), n=len(v))


def view(r, v):
    """client- or global-view macro-F1 of a run (FedLite-LA: fixed setting)."""
    if "grid" in r:
        return r["grid"][FIX]["cli" if v == "client" else "glo"]
    return r["client"]["f1"] if v == "client" else r["glob"]["f1"]


def far(r):
    return r["grid"][FIX]["glo_far"] if "grid" in r else r["glob"]["far"]


S = {}
for ds, (f2, f3) in DS.items():
    R = json.load(open(f2))["runs"]; out = {}
    seeds = lambda pre: sorted(int(k.rsplit("s=", 1)[1]) for k in R if k.startswith(pre))
    # ---------------- equivalence
    eq = {}
    for tag, pre in (("a=0.5", ""), ("a=0.1", ""), ("r300 a=0.5", "r300_"), ("r300 a=0.1", "r300_")):
        al = tag.split()[-1]
        pairs = (("fedavg_comp", "fedavg"), ("fedlitep", "fedper"), ("la2", "fedavg_comp"), ("la2", "fedavg"))
        for a_, b_ in pairs:
            ka = (pre if a_ != "la2" else "") + a_; kb = pre + b_
            if pre and a_ == "la2":
                continue
            ss = [s for s in seeds(f"{kb}|{al}|") if f"{ka}|{al}|s={s}" in R]
            if len(ss) < 3:
                continue
            for v in ("client", "global"):
                d = [view(R[f"{ka}|{al}|s={s}"], v) - view(R[f"{kb}|{al}|s={s}"], v) for s in ss]
                eq[f"{tag}|{a_}-{b_}|{v}"] = tost(d)
    out["equiv"] = eq
    # ---------------- rounds / bytes to target (alpha = 0.5, 100 rounds)
    cen = np.mean([R[k]["client"]["f1"] for k in R if k.startswith("central|a=0.5|")])
    tgt = 0.95 * cen; bt = {"target": float(tgt)}
    for m in ("fedavg", "fedprox", "fedavg_comp", "fedper", "ditto", "fedlitep"):
        rr = [R[k] for k in R if k.startswith(f"{m}|a=0.5|")]
        rounds = []
        for r in rr:
            c = np.asarray(r["curve"]["test_f1"] if isinstance(r["curve"], dict) else r["curve"])
            hit = np.flatnonzero(c >= tgt)
            rounds.append(int(hit[0]) + 1 if len(hit) else None)
        got = [x for x in rounds if x is not None]
        up = rr[0]["uplink"]
        bt[m] = dict(reached=len(got), n=len(rr), uplink=up,
                     rounds=med(got) if got else None, kbytes=med([x * up / 1e3 for x in got]) if got else None)
    out["bytes"] = bt
    # ---------------- false-alarm medians and ranges (global view)
    fa = {}
    for al in ("a=0.5", "a=0.1"):
        for m in ("local", "fedavg", "fedprox", "fedavg_comp", "fedper", "ditto", "fedlitep", "fedrod", "la2"):
            rr = [R[k] for k in R if k.startswith(f"{m}|{al}|")]
            if rr:
                fa[f"{al}|{m}"] = med([far(r) for r in rr])
    out["far"] = fa
    # ---------------- third-revision runs
    if os.path.exists(f3):
        R3 = json.load(open(f3)); r3 = R3["runs"]; out["info"] = R3.get("info", {})
        # Ditto lambda at alpha = 0.1
        dt = {}
        for lam, pre in (("0.01", "ditto_lam=0.01|a=0.1|"), ("0.1", None), ("1.0", "ditto_lam=1.0|a=0.1|")):
            src = r3 if pre else R; pre = pre or "ditto|a=0.1|"
            rr = [src[k] for k in src if k.startswith(pre)]
            if rr:
                dt[lam] = dict(client=ci([r["client"]["f1"] for r in rr]), glob=ci([r["glob"]["f1"] for r in rr]),
                               far=med([r["glob"]["far"] for r in rr]))
        out["ditto_a01"] = dt
        for part, tags in (("time", ("a=0.5", "a=0.1")), ("host", ("",))):
            tab = {}
            for tg in tags:
                for m in ("local", "fedavg", "fedavg_comp", "fedper", "ditto", "fedlitep", "fedrod", "la2"):
                    pre = f"{part}_{m}|{tg + '|' if tg else ''}"
                    rr = {int(k.rsplit("s=", 1)[1]): r3[k] for k in r3 if k.startswith(pre)}
                    if not rr:
                        continue
                    e = dict(client=ci([view(r, "client") for r in rr.values()]), glob=ci([view(r, "global") for r in rr.values()]),
                             far=med([far(r) for r in rr.values()]), n=len(rr))
                    ref = {int(k.rsplit("s=", 1)[1]): r3[k] for k in r3 if k.startswith(f"{part}_fedavg_comp|{tg + '|' if tg else ''}")}
                    cs = sorted(set(rr) & set(ref))
                    if m != "fedavg_comp" and cs:
                        e["d_client"] = ci([view(rr[s], "client") - view(ref[s], "client") for s in cs])
                        e["d_glob"] = ci([view(rr[s], "global") - view(ref[s], "global") for s in cs])
                    if m == "fedrod":
                        e["generic"] = dict(client=ci([r["generic"]["client"]["f1"] for r in rr.values()]),
                                            glob=ci([r["generic"]["glob"]["f1"] for r in rr.values()]))
                    tab[f"{tg}|{m}" if tg else m] = e
            if tab:
                out[part] = tab
    S[ds] = out
json.dump(S, open("summary_rev3.json", "w"), indent=1)
print(json.dumps({k: {kk: (vv if kk != "far" else "...") for kk, vv in v.items() if kk in ("bytes",)} for k, v in S.items()}, indent=1))
for ds in S:
    for k, v in S[ds]["equiv"].items():
        print(ds, k, f"{v['m']:+.4f} [{v['lo']:+.4f},{v['hi']:+.4f}] equiv={v['equiv']}")

# ---------------- medians and ranges of the global false-alarm rate for every run group (all tables)
def far_any(r):
    if "grid" in r:
        return r["grid"][FIX]["glo_far"]
    if "glob" in r and isinstance(r["glob"], dict) and "far" in r["glob"]:
        return r["glob"]["far"]
    return None


FARS = {}
for ds, (f2, f3) in DS.items():
    out = {}
    for fn in (f2, f3):
        if not os.path.exists(fn):
            continue
        R = json.load(open(fn))["runs"]
        groups = {}
        for k, r in R.items():
            if "|s=" not in k:
                continue
            g = k.rsplit("|s=", 1)[0]
            v = far_any(r)
            if v is not None:
                groups.setdefault(g, []).append(v)
            if "generic" in r:
                groups.setdefault(g + "|generic", []).append(r["generic"]["glob"]["far"])
            if "lam_sweep" in r:
                for l_, e in r["lam_sweep"].items():
                    groups.setdefault(g + f"|lam={l_}", []).append(e["glob"]["far"])
            if "selg" in r and "glob" in r["selg"]:
                groups.setdefault(g + "|selg", []).append(r["selg"]["glob"]["far"])
        for g, v in groups.items():
            out[g] = med(v)
    FARS[ds] = out
json.dump(FARS, open("far_rev3.json", "w"), indent=0)
