"""Summaries of rev2_insdn.json and rev2_ton.json -> summary_rev2.json (numbers quoted in the second revision).
Every interval is mean +- half-width of the 95% Student-t interval over runs; differences are paired by run."""
import json, sys
import numpy as np
from scipy import stats

FILES = {"InSDN": "rev2_insdn.json", "TONIoT": "rev2_ton.json"}


def ci(v):
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], float)
    if len(v) == 0:
        return None
    if len(v) == 1:
        return [float(v[0]), 0.0, 1]
    h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return [float(v.mean()), float(h), int(len(v))]


def runs(R, prefix, tag, seeds):
    out = []
    for s in seeds:
        k = f"{prefix}|{tag}|s={s}"
        if k in R:
            out.append(R[k])
    return out


def get(r, path):
    for p in path.split("."):
        r = r[p]
    return r


S = {}
for ds, fn in FILES.items():
    try:
        D = json.load(open(fn))
    except FileNotFoundError:
        continue
    R = D["runs"]; out = {}
    seeds_all = sorted({int(k.split("s=")[1]) for k in R})
    for al in ("0.5", "0.1"):
        tag = f"a={al}"
        main = {}
        for m in ("central", "tree", "local", "fedavg", "fedprox", "fedavg_comp", "fedper", "ditto", "fedlitep",
                  "fedlitepg", "fedrod", "fedrep", "fedbabu"):
            rr = runs(R, m, tag, seeds_all)
            if not rr:
                continue
            e = dict(n=len(rr), client=ci([r["client"]["f1"] for r in rr]), glob=ci([r["glob"]["f1"] for r in rr]),
                     acc=ci([r["glob"]["acc"] for r in rr]), far=ci([r["glob"]["far"] for r in rr]),
                     far_runs=[float(r["glob"]["far"]) for r in rr],
                     recall=[ci([r["glob"]["recall"][c] for r in rr]) for c in range(6)])
            if "uplink" in rr[0] and rr[0]["uplink"] is not None:
                e["uplink"] = rr[0]["uplink"]
            if "latency_ms" in rr[0]:
                e["latency"] = float(np.mean([r["latency_ms"] for r in rr]))
            if "best_round" in rr[0] and rr[0]["best_round"] is not None:
                e["best_round"] = [int(min(r["best_round"] for r in rr)), int(max(r["best_round"] for r in rr))]
            if "selg" in rr[0]:
                e["selg_client"] = ci([r["selg"]["client"]["f1"] for r in rr])
                e["selg_glob"] = ci([r["selg"]["glob"]["f1"] for r in rr])
                e["selg_d_client"] = ci([r["selg"]["client"]["f1"] - r["client"]["f1"] for r in rr])
                e["selg_d_glob"] = ci([r["selg"]["glob"]["f1"] - r["glob"]["f1"] for r in rr])
            if "generic" in rr[0]:
                e["generic_client"] = ci([r["generic"]["client"]["f1"] for r in rr])
                e["generic_glob"] = ci([r["generic"]["glob"]["f1"] for r in rr])
                e["generic_far"] = ci([r["generic"]["glob"]["far"] for r in rr])
            if "lam_sweep" in rr[0]:
                e["lam"] = {l: dict(client=ci([r["lam_sweep"][l]["client"]["f1"] for r in rr]),
                                    glob=ci([r["lam_sweep"][l]["glob"]["f1"] for r in rr]),
                                    far=ci([r["lam_sweep"][l]["glob"]["far"] for r in rr])) for l in rr[0]["lam_sweep"]}
            if "curve" in rr[0] and rr[0]["curve"]:
                e["curve_mean"] = np.mean([r["curve"] for r in rr], 0).tolist()
            main[m] = e
        # FedLite-LA variants
        la = runs(R, "la2", tag, seeds_all)
        if la:
            lv = {}
            for rule in [k for k in la[0] if k != "grid"]:
                lv[rule] = dict(client=ci([r[rule]["cli"] for r in la]), glob=ci([r[rule]["glo"] for r in la]),
                                far=ci([r[rule]["glo_far"] for r in la]),
                                sel=[r[rule]["sel"] for r in la] if not rule.endswith("pernode") else None)
            lv["n"] = len(la)
            main["la"] = lv
        out[tag] = main
    # paired differences used in the text
    def pd(tag, a, b, view, seeds=None):
        ra = {int(k.split("s=")[1]): v for k, v in R.items() if k.startswith(a + "|" + tag + "|")}
        rb = {int(k.split("s=")[1]): v for k, v in R.items() if k.startswith(b + "|" + tag + "|")}
        common = sorted(set(ra) & set(rb))
        if seeds is not None:
            common = [s for s in common if s in seeds]
        def val(r, nm):
            if nm.startswith("la2:"):
                return r[nm.split(":", 1)[1]]["cli" if view == "client" else "glo"]
            return r[view]["f1"] if view in ("client", "glob") else r["glob"][view]
        return ci([val(ra[s], a) - val(rb[s], b) for s in common])
    out["pairs"] = {}
    for tag in ("a=0.5", "a=0.1"):
        for a, b in (("fedlitep", "fedavg"), ("fedlitep", "fedper"), ("fedlitep", "ditto"), ("fedlitep", "local"),
                     ("fedlitep", "central"), ("fedper", "fedavg"), ("fedlitep", "fedavg_comp"), ("fedlitepg", "fedlitep"),
                     ("fedlitepg", "fedavg"), ("fedrod", "fedlitep"), ("fedrep", "fedlitep")):
            for view in ("client", "glob"):
                out["pairs"][f"{tag}|{a}-{b}|{view}"] = pd(tag, a, b, view)
    # LA pairs (rule-specific), vs building blocks
    for tag in ("a=0.5", "a=0.1"):
        la = {int(k.split("s=")[1]): v for k, v in R.items() if k.startswith("la2|" + tag + "|")}
        for base in ("fedlitep", "fedavg_comp", "fedavg", "ditto", "fedrod", "fedrep", "fedbabu", "fedper"):
            rb = {int(k.split("s=")[1]): v for k, v in R.items() if k.startswith(base + "|" + tag + "|")}
            cs = sorted(set(la) & set(rb))
            for rule in ("local|pooled", "local|fedcv", "local|pernode", "corr|pooled", "corr|fedcv", "corr|pernode", "eff|pooled", "eff|fedcv"):
                out["pairs"][f"{tag}|LA[{rule}]-{base}|client"] = ci([la[s][rule]["cli"] - rb[s]["client"]["f1"] for s in cs])
                out["pairs"][f"{tag}|LA[{rule}]-{base}|glob"] = ci([la[s][rule]["glo"] - rb[s]["glob"]["f1"] for s in cs])
    # tuning
    tune = {}
    for key in ("fedprox_mu=0.001", "fedprox_mu=0.1", "ditto_lam=0.01", "ditto_lam=1.0"):
        rr = runs(R, key, "a=0.5", seeds_all)
        if rr:
            tune[key] = dict(client=ci([r["client"]["f1"] for r in rr]), glob=ci([r["glob"]["f1"] for r in rr]),
                             far=ci([r["glob"]["far"] for r in rr]), n=len(rr))
    out["tune"] = tune
    # no ports
    npo = {}
    for tag in ("a=0.5", "a=0.1"):
        for m in ("fedavg", "fedavg_comp", "fedlitep"):
            rr = runs(R, "noport_" + m, tag, seeds_all)
            if rr:
                base = runs(R, m, tag, [int(k.split("s=")[1]) for k in R if k.startswith("noport_" + m + "|" + tag)])
                npo[f"{tag}|{m}"] = dict(client=ci([r["client"]["f1"] for r in rr]), glob=ci([r["glob"]["f1"] for r in rr]),
                                         far=ci([r["glob"]["far"] for r in rr]), n=len(rr),
                                         d_client=ci([a["client"]["f1"] - b["client"]["f1"] for a, b in zip(rr, base)]),
                                         d_glob=ci([a["glob"]["f1"] - b["glob"]["f1"] for a, b in zip(rr, base)]))
        la = runs(R, "noport_la2", tag, seeds_all)
        if la:
            lb = runs(R, "la2", tag, [int(k.split("s=")[1]) for k in R if k.startswith("noport_la2|" + tag)])
            for rule in ("local|pooled", "local|fedcv", "corr|pooled"):
                npo[f"{tag}|la[{rule}]"] = dict(client=ci([r[rule]["cli"] for r in la]), glob=ci([r[rule]["glo"] for r in la]),
                                                far=ci([r[rule]["glo_far"] for r in la]), n=len(la),
                                                d_client=ci([a[rule]["cli"] - b[rule]["cli"] for a, b in zip(la, lb)]),
                                                d_glob=ci([a[rule]["glo"] - b[rule]["glo"] for a, b in zip(la, lb)]))
    out["noport"] = npo
    # 300 rounds
    r3 = {}
    for tag in ("a=0.5", "a=0.1"):
        for m in ("fedavg", "fedavg_comp", "fedper", "ditto", "fedlitep"):
            rr = runs(R, "r300_" + m, tag, seeds_all)
            if rr:
                r3[f"{tag}|{m}"] = dict(client=ci([r["client"]["f1"] for r in rr]), glob=ci([r["glob"]["f1"] for r in rr]),
                                        far=ci([r["glob"]["far"] for r in rr]), n=len(rr),
                                        best_round=[int(min(r["best_round"] for r in rr)), int(max(r["best_round"] for r in rr))],
                                        last50=ci([np.mean(r["curve"][-1]) - np.mean(r["curve"][-51]) for r in rr]))
        la = {int(k.split("s=")[1]): v for k, v in R.items() if k.startswith("r300_la2|" + tag + "|")}
        if la:
            for rule in ("local|pooled", "local|fedcv", "corr|pooled", "local|pernode"):
                r3[f"{tag}|la[{rule}]"] = dict(client=ci([v[rule]["cli"] for v in la.values()]),
                                              glob=ci([v[rule]["glo"] for v in la.values()]),
                                              far=ci([v[rule]["glo_far"] for v in la.values()]), n=len(la))
                for base in ("fedlitep", "ditto", "fedavg_comp", "fedper"):
                    rb = {int(k.split("s=")[1]): v for k, v in R.items() if k.startswith(f"r300_{base}|{tag}|")}
                    cs = sorted(set(la) & set(rb))
                    r3[f"{tag}|la[{rule}]-{base}"] = dict(client=ci([la[s][rule]["cli"] - rb[s]["client"]["f1"] for s in cs]),
                                                          glob=ci([la[s][rule]["glo"] - rb[s]["glob"]["f1"] for s in cs]))
    out["r300"] = r3
    # poisoning
    po = {}
    for k in R:
        if k.startswith("poison|"):
            _, nm, fr, s = k.split("|")
            po.setdefault(f"{nm}|{fr}", []).append(R[k])
    out["poison"] = {k: dict(client=ci([r["client"]["f1"] for r in v]), glob=ci([r["glob"]["f1"] for r in v]),
                             miss=ci([r["glob"]["miss"] for r in v]), n=len(v)) for k, v in po.items()}
    out["meta"] = dict(n_used=D["meta"].get("n_used"), dropped_ports=D.get("dropped_ports"))
    S[ds] = out


def fixed_rule(S_src, S_dst):
    return None


# FedLite-LA with one fixed setting transferred across datasets (chosen on the other dataset's validation criterion)
for ds, other in (("InSDN", "TONIoT"), ("TONIoT", "InSDN")):
    try:
        Dsrc = json.load(open(FILES[other]))["runs"]; Ddst = json.load(open(FILES[ds]))["runs"]
    except FileNotFoundError:
        continue
    for pr in ("local", "corr"):
        # source: mean over runs and both alphas of the pooled-validation criterion, per grid point
        crit = {}
        for k, v in Dsrc.items():
            if k.startswith("la2|"):
                for g, m in v["grid"].items():
                    if g.startswith(pr + "|"):
                        crit.setdefault(g, []).append(0.5 * (m["val_cli"] + m["val_glo"]))
        if not crit:
            continue
        gbest = max(crit, key=lambda g: np.mean(crit[g]))
        for al in ("0.5", "0.1"):
            lak = {int(k.split("s=")[1]): v for k, v in Ddst.items() if k.startswith(f"la2|a={al}|")}
            S[ds].setdefault("fixed", {})[f"a={al}|{pr}"] = dict(
                setting=gbest, client=ci([v["grid"][gbest]["cli"] for v in lak.values()]),
                glob=ci([v["grid"][gbest]["glo"] for v in lak.values()]), far=ci([v["grid"][gbest]["glo_far"] for v in lak.values()]))
            for base in ("fedlitep", "fedavg_comp"):
                rb = {int(k.split("s=")[1]): v for k, v in Ddst.items() if k.startswith(f"{base}|a={al}|")}
                cs = sorted(set(lak) & set(rb))
                S[ds]["fixed"][f"a={al}|{pr}|-{base}"] = dict(
                    client=ci([lak[s]["grid"][gbest]["cli"] - rb[s]["client"]["f1"] for s in cs]),
                    glob=ci([lak[s]["grid"][gbest]["glo"] - rb[s]["glob"]["f1"] for s in cs]))
        # 300 rounds with the same fixed setting
        for al in ("0.5", "0.1"):
            lak = {int(k.split("s=")[1]): v for k, v in Ddst.items() if k.startswith(f"r300_la2|a={al}|")}
            if lak:
                S[ds].setdefault("fixed", {})[f"r300|a={al}|{pr}"] = dict(
                    setting=gbest, client=ci([v["grid"][gbest]["cli"] for v in lak.values()]),
                    glob=ci([v["grid"][gbest]["glo"] for v in lak.values()]), far=ci([v["grid"][gbest]["glo_far"] for v in lak.values()]))

json.dump(S, open("summary_rev2.json", "w"), indent=1)
print("written summary_rev2.json", {k: list(v) for k, v in S.items()})
