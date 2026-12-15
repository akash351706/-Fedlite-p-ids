"""Formatted table rows for the second revision of the FedLite-P manuscript, from summary_rev2.json -> tables_rev2.json."""
import json
S = json.load(open("summary_rev2.json"))
NM = {"central": "Centralized MLP", "tree": "Decision tree (depth 10)", "local": "Local-only", "fedavg": "FedAvg",
      "fedprox": "FedProx", "fedavg_comp": "FedAvg + top-k/int8", "fedper": "FedPer", "ditto": "Ditto", "fedlitep": "**FedLite-P**",
      "fedlitepg": "FedLite-PG (λ = 0.5)", "fedrod": "Fed-RoD (personalized)", "fedrep": "FedRep", "fedbabu": "FedBABU"}


def c(x, d=3):
    if x is None:
        return "–"
    s = f"{x[0]:.{d}f} ± {x[1]:.{d}f}"
    return s.replace("-", "−")


def pd(x, d=3):
    if x is None:
        return "–"
    v = f"{x[0]:+.{d}f}".replace("-", "−")
    return f"{v} ± {x[1]:.{d}f}"


def m3(x):
    return "–" if x is None else f"{x[0]:.3f}"


def bold(row):
    return [f"**{v}**" if v and v != "–" and not v.startswith("**") else v for v in row]


T = {}
I5 = S["InSDN"]["a=0.5"]; I1 = S["InSDN"]["a=0.1"]; O5 = S["TONIoT"]["a=0.5"]; O1 = S["TONIoT"]["a=0.1"]
FIX = "local|0.25|0.1"

# Table 2: InSDN main (10 runs)
rows = []
for k in ("central", "tree", "local", "fedavg", "fedprox", "fedavg_comp", "fedper", "ditto", "fedlitep"):
    e = I5[k]
    up = "–" if k in ("central", "tree") else f"{e.get('uplink', 0):,}"
    r = [NM[k], c(e["client"]), c(e["glob"]), c(e["acc"]), c(e["far"]), up, f"{e['latency']:.3f}"]
    rows.append(bold(r) if k == "fedlitep" else r)
T["t2"] = rows
T["t2_far_runs"] = {k: I5[k]["far_runs"] for k in ("fedlitep", "fedper", "local", "fedavg")}

# Table 4: InSDN strong-skew global view (new)
rows = []
for k in ("central", "local", "fedavg", "fedprox", "fedavg_comp", "fedper", "ditto", "fedlitep"):
    if k in I1:
        e = I1[k]; rows.append([NM[k].replace("**", ""), c(e["client"]), c(e["glob"]), c(e["far"])])
T["t4b"] = rows

# Table 5: per-class recall on the global view, InSDN alpha = 0.5
rows = []
for k in ("central", "tree", "local", "fedavg", "fedprox", "fedavg_comp", "fedper", "ditto", "fedlitep", "fedlitepg"):
    e = I5[k]; rows.append([NM[k]] + [f"{r[0]:.2f} ± {r[1]:.2f}" for r in e["recall"]])
T["t5"] = rows

# Table 6: FedLite-PG lambda sweep
lam = I5["fedlitepg"]["lam"]
T["t6"] = [[l, c(lam[l]["client"]), c(lam[l]["glob"]), c(lam[l]["far"])] for l in ("0.0", "0.25", "0.5", "0.75", "1.0")]

# Table 7: poisoning
P = S["InSDN"]["poison"]; rows = []
for fr in ("0.0", "0.1", "0.2"):
    for nm, lab in (("fedavg", "FedAvg (mean)"), ("fedavg_trim", "FedAvg (trimmed)"), ("fedlitep", "FedLite-P (mean)"), ("fedlitep_trim", "FedLite-P (trimmed)")):
        e = P.get(f"{nm}|frac={fr}")
        if e:
            rows.append([lab, f"{int(float(fr) * 100)}%", c(e["client"]), c(e["glob"]), c(e["miss"])])
T["t7"] = rows

# Table 8: TON_IoT
rows = []
for k in ("central", "tree", "local", "fedavg", "fedprox", "fedavg_comp", "fedper", "ditto", "fedlitep", "fedlitepg"):
    a = O5.get(k); b = O1.get(k)
    rows.append([NM[k].replace("**", ""), c(a["client"]), c(a["glob"]), m3(a["far"]),
                 c(b["client"]) if b else "–", c(b["glob"]) if b else "–", m3(b["far"]) if b else "–"])
fa = S["TONIoT"]["fixed"]
rows.append(["**FedLite-LA**", f"**{c(fa['a=0.5|local']['client'])}**", f"**{c(fa['a=0.5|local']['glob'])}**", f"**{m3(fa['a=0.5|local']['far'])}**",
             f"**{c(fa['a=0.1|local']['client'])}**", f"**{c(fa['a=0.1|local']['glob'])}**", f"**{m3(fa['a=0.1|local']['far'])}**"])
T["t8"] = rows

# Table 9: FedLite-LA tuning rules and priors (absolute values)
rows = []
for ds, dn in (("TONIoT", "TON_IoT"), ("InSDN", "InSDN")):
    for al in ("0.5", "0.1"):
        L = S[ds][f"a={al}"]["la"]; Fx = S[ds]["fixed"]
        sh = S[ds][f"a={al}"]["fedavg_comp"]
        rows.append([dn, al, "Shared model (τ = 0)", c(sh["client"]), c(sh["glob"])])
        rows.append([dn, al, "Fixed τ = 0.25, ε = 0.1 (from the other dataset)", c(Fx[f"a={al}|local"]["client"]), c(Fx[f"a={al}|local"]["glob"])])
        rows.append([dn, al, "Pooled validation, local prior", c(L["local|pooled"]["client"]), c(L["local|pooled"]["glob"])])
        rows.append([dn, al, "Pooled validation, ratio of priors", c(L["corr|pooled"]["client"]), c(L["corr|pooled"]["glob"])])
        rows.append([dn, al, "Node-held validation, federated choice", c(L["local|fedcv"]["client"]), c(L["local|fedcv"]["glob"])])
        rows.append([dn, al, "Node-held validation, per-node choice", c(L["local|pernode"]["client"]), c(L["local|pernode"]["glob"])])
T["t9"] = rows

# Table 10: tuning
rows = []
for key, lab in (("fedprox_mu=0.001", "FedProx, μ = 0.001"), ("fedprox", "FedProx, μ = 0.01"), ("fedprox_mu=0.1", "FedProx, μ = 0.1"),
                 ("ditto_lam=0.01", "Ditto, λ = 0.01"), ("ditto", "Ditto, λ = 0.1"), ("ditto_lam=1.0", "Ditto, λ = 1")):
    r = [lab]
    for ds in ("InSDN", "TONIoT"):
        e = S[ds]["tune"].get(key) if "=" in key else S[ds]["a=0.5"][key]
        r += [c(e["client"]) if e else "–", c(e["glob"]) if e else "–"]
    rows.append(r)
T["t10"] = rows

# Table 11: 300 rounds, both alphas
rows = []
for al in ("0.5", "0.1"):
    for k, lab in (("fedavg", "FedAvg"), ("fedavg_comp", "FedAvg + top-k/int8"), ("fedper", "FedPer"), ("ditto", "Ditto"), ("fedlitep", "FedLite-P")):
        r = [al, lab]
        for ds in ("InSDN", "TONIoT"):
            e = S[ds]["r300"].get(f"a={al}|{k}")
            r += [c(e["client"]) if e else "–", c(e["glob"]) if e else "–", m3(e["far"]) if e else "–"]
        rows.append(r)
    r = [al, "**FedLite-LA**"]
    for ds in ("InSDN", "TONIoT"):
        e = S[ds].get("fixed", {}).get(f"r300|a={al}|local")
        r += [f"**{c(e['client'])}**" if e else "–", f"**{c(e['glob'])}**" if e else "–", f"**{m3(e['far'])}**" if e else "–"]
    rows.append(r)
T["t11"] = rows

# Table 12: Fed-RoD, FedRep, FedBABU vs FedLite-LA (fixed setting)
rows = []
for ds, dn in (("TONIoT", "TON_IoT"), ("InSDN", "InSDN")):
    for al in ("0.5", "0.1"):
        M = S[ds][f"a={al}"]
        for k, lab in (("fedrep", "FedRep"), ("fedbabu", "FedBABU"), ("fedrod", "Fed-RoD, personalized")):
            e = M[k]; rows.append([dn, al, lab, c(e["client"]), c(e["glob"]), m3(e["far"])])
        e = M["fedrod"]; rows.append([dn, al, "Fed-RoD, generic", c(e["generic_client"]), c(e["generic_glob"]), m3(e["generic_far"])])
        fx = S[ds]["fixed"][f"a={al}|local"]
        rows.append([dn, al, "**FedLite-LA**", f"**{c(fx['client'])}**", f"**{c(fx['glob'])}**", f"**{m3(fx['far'])}**"])
T["t12"] = rows

# Table 13: no port features
rows = []
for ds, dn in (("InSDN", "InSDN"), ("TONIoT", "TON_IoT")):
    for al in ("0.5", "0.1"):
        N = S[ds]["noport"]
        for k, lab in (("fedavg", "FedAvg"), ("fedavg_comp", "FedAvg + top-k/int8"), ("fedlitep", "FedLite-P"), ("la_fixed", "FedLite-LA")):
            e = N.get(f"a={al}|{k}")
            if e:
                rows.append([dn, al, lab, c(e["client"]), c(e["glob"]), pd(e["d_client"]), pd(e["d_glob"])])
T["t13"] = rows

# Table 14: round selection on the global view
rows = []
for ds, dn in (("InSDN", "InSDN"), ("TONIoT", "TON_IoT")):
    for al in ("0.5", "0.1"):
        M = S[ds][f"a={al}"]
        for k in ("local", "fedper", "ditto", "fedlitep", "fedlitepg", "fedrod", "fedavg_comp"):
            e = M.get(k)
            if e and e.get("selg_d_client"):
                rows.append([dn, al, NM[k].replace("**", ""), pd(e["selg_d_client"]), pd(e["selg_d_glob"])])
T["t14"] = rows
json.dump(T, open("tables_rev2.json", "w"), indent=1, ensure_ascii=False)
print("ok", {k: len(v) for k, v in T.items() if isinstance(v, list)})
