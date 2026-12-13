import json, sys, numpy as np
from scipy import stats
def ci(x):
    x = np.asarray(x, float); return [float(x.mean()), float(stats.t.ppf(.975, len(x)-1) * x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0]
def collect(R, method, al, view, key="f1"):
    v = []
    for s in range(5):
        k = f"{method}|a={al}|s={s}"
        if k in R: v.append(R[k][view][key])
    return v
def summarize(path, label):
    R = json.load(open(path))["runs"]; S = {}
    for al in ("0.5", "0.1"):
        for m in ["central", "tree", "local", "fedavg", "fedprox", "fedprox_mu=0.001", "fedprox_mu=0.1", "fedavg_comp",
                  "fedper", "ditto", "ditto_lam=0.01", "ditto_lam=1.0", "fedlitep", "fedlitepg", "fedlitela"]:
            c = collect(R, m, al, "client"); g = collect(R, m, al, "glob"); f = collect(R, m, al, "glob", "far")
            if not c: continue
            row = dict(n=len(c), client=ci(c), glob=ci(g), far=ci(f))
            rc = [R[f"{m}|a={al}|s={s}"]["glob"]["recall"] for s in range(5) if f"{m}|a={al}|s={s}" in R]
            row["recall"] = np.mean(np.array(rc, float), 0).tolist()
            if m == "fedlitela":
                row["tau_eps"] = [(R[f"{m}|a={al}|s={s}"]["tau"], R[f"{m}|a={al}|s={s}"]["eps"]) for s in range(5) if f"{m}|a={al}|s={s}" in R]
                for base in ("fedlitep", "fedavg_comp", "fedavg"):
                    for view in ("client", "glob"):
                        a_ = collect(R, m, al, view); b_ = collect(R, base, al, view)
                        if len(a_) == len(b_) == 5:
                            row[f"diff_{base}_{view}"] = ci(np.array(a_) - np.array(b_))
                sw = [R[f"{m}|a={al}|s={s}"]["sweep"] for s in range(5) if f"{m}|a={al}|s={s}" in R]
                row["sweep"] = {t: {v: float(np.mean([x[t][v] for x in sw])) for v in ("client", "glob", "far")} for t in sw[0]}
            S[f"{m}|{al}"] = row
            print(f"{label} a={al} {m:18s} n={len(c)} cli={row['client'][0]:.3f}±{row['client'][1]:.3f} glob={row['glob'][0]:.3f}±{row['glob'][1]:.3f} far={row['far'][0]:.3f}")
        if f"fedlitela|{al}" in S:
            r = S[f"fedlitela|{al}"]; print("   LA tau/eps", r["tau_eps"]); print("   diffs", {k: [round(x, 3) for x in v] for k, v in r.items() if k.startswith("diff")})
    return S
out = {}
for p, l in (("rev_ton.json", "TON"), ("rev_insdn.json", "InSDN")):
    try: out[l] = summarize(p, l)
    except FileNotFoundError: pass
json.dump(out, open("summary_rev.json", "w"), indent=1)
