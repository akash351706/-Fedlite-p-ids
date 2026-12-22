"""FedLite-Switch analysis -> summary_rev4.json. The setting (eps, conf) is chosen once, on the validation sets of the
InSDN Dirichlet alpha = 0.5 runs (mean of client- and global-view validation macro-F1), and then applied unchanged to
every other setting and to TON_IoT."""
import json, os
import numpy as np
from scipy import stats


def ci(v):
    v = np.asarray(v, float); n = len(v)
    return dict(m=float(v.mean()), h=float(stats.t.ppf(0.975, n - 1) * v.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan"), n=n)


def med(v):
    v = np.asarray(v, float); return dict(med=float(np.median(v)), lo=float(v.min()), hi=float(v.max()))


A = {ds: json.load(open(f))["runs"] for ds, f in (("InSDN", "rev4_insdn.json"), ("TON_IoT", "rev4_ton.json")) if os.path.exists(f)}
sel_runs = [r for k, r in A["InSDN"].items() if k.startswith("dir|a=0.5|")]
cands = [k for k in sel_runs[0] if k.startswith("switch|")]
score = {k: np.mean([0.5 * (r[k]["val_cli"] + r[k]["val_glo"]) for r in sel_runs]) for k in cands}
FIX = max(score, key=score.get)
S = {"fixed": FIX, "val_score": score}
for ds, R in A.items():
    groups = sorted({k.rsplit("|s=", 1)[0] for k in R})
    S[ds] = {}
    for g in groups:
        rr = [R[k] for k in R if k.rsplit("|s=", 1)[0] == g]
        e = {}
        for nm in ("shared", "private", FIX):
            e[nm.split("|")[0]] = dict(cli=ci([r[nm]["cli"] for r in rr]), glo=ci([r[nm]["glo"] for r in rr]),
                                       far=med([r[nm]["glo_far"] for r in rr]))
        e["d_cli_vs_shared"] = ci([r[FIX]["cli"] - r["shared"]["cli"] for r in rr])
        e["d_glo_vs_shared"] = ci([r[FIX]["glo"] - r["shared"]["glo"] for r in rr])
        e["d_cli_vs_private"] = ci([r[FIX]["cli"] - r["private"]["cli"] for r in rr])
        e["d_glo_vs_private"] = ci([r[FIX]["glo"] - r["private"]["glo"] for r in rr])
        e["private_share_client"] = float(np.mean([r[FIX]["private_share_client"] for r in rr]))
        e["private_share_global"] = float(np.mean([r[FIX]["private_share_global"] for r in rr]))
        e["uplink"] = rr[0]["uplink"]
        S[ds][g] = e
json.dump(S, open("summary_rev4.json", "w"), indent=1)
print("fixed setting", FIX)
for ds in A:
    for g, e in S[ds].items():
        print(ds, g, "shared %.3f/%.3f private %.3f/%.3f switch %.3f/%.3f  d_cli %+.3f±%.3f d_glo %+.3f±%.3f far %.3f share %.2f/%.2f" % (
            e["shared"]["cli"]["m"], e["shared"]["glo"]["m"], e["private"]["cli"]["m"], e["private"]["glo"]["m"], e["switch"]["cli"]["m"], e["switch"]["glo"]["m"],
            e["d_cli_vs_shared"]["m"], e["d_cli_vs_shared"]["h"], e["d_glo_vs_shared"]["m"], e["d_glo_vs_shared"]["h"], e["switch"]["far"]["med"],
            e["private_share_client"], e["private_share_global"]))
