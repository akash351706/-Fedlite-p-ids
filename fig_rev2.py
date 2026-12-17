"""Figures 1-4 of the second revision (legends name FedLite-P). Plain matplotlib, run from this folder.
fig2_rho.png: client view vs uplink (sweeps100_raw.json, rho sweep; rho = 0.1 from rev2_insdn.json)
fig1_alpha.png: client view vs alpha (alpha = 0.1, 0.5 from rev2_insdn.json; 1 and inf from sweeps100_raw.json)
fig3_rounds.png: client view vs round (rev2_insdn.json, alpha = 0.5, ten runs)
fig4_la.png: FedLite-LA tau sweep (eps = 0.01, test values) on both datasets"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "savefig.dpi": 400, "savefig.bbox": "tight", "axes.titlelocation": "left"})
NM = {"local": "Local-only", "fedavg": "FedAvg", "fedprox": "FedProx", "fedavg_comp": "FedAvg + top-k/int8", "fedper": "FedPer",
      "ditto": "Ditto", "fedlitep": "FedLite-P"}
STY = {"local": ("#7f7f7f", "v", "--"), "fedavg": ("#9ecae1", "s", "-"), "fedprox": ("#6baed6", "D", "-"), "fedavg_comp": ("#2171b5", "^", "-"),
       "fedper": ("#fdae6b", "<", ":"), "ditto": ("#e6550d", ">", ":"), "fedlitep": ("#000000", "o", "-")}
OLD = json.load(open("sweeps100_raw.json")); NEW = json.load(open("rev2_insdn.json"))["runs"]


def ci(v):
    v = np.asarray(v, float); return v.mean(), (stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0)


def new(m, al):
    return [v for k, v in NEW.items() if k.startswith(f"{m}|a={al}|")]


# Fig. 2: alpha sweep
xs = [0.1, 0.5, 1.0, 10.0]; xl = ["0.1", "0.5", "1", "∞ (IID)"]
fig, ax = plt.subplots(figsize=(3.5, 2.8))
for m in ("local", "fedavg", "fedprox", "fedavg_comp", "fedper", "ditto", "fedlitep"):
    c, mk, ls = STY[m]; ys = []
    for al in ("0.1", "0.5"):
        ys.append(ci([r["client"]["f1"] for r in new(m, al)]))
    for key in ("1.0", "inf"):
        ys.append(ci([OLD["alpha"][key][s][m]["client"]["f1"] for s in OLD["alpha"][key]]))
    ax.errorbar(xs, [y[0] for y in ys], yerr=[y[1] for y in ys], color=c, marker=mk, ls=ls, ms=4, capsize=2,
                lw=2 if m == "fedlitep" else 1, label=NM[m])
ax.set_xscale("log"); ax.set_xticks(xs); ax.set_xticklabels(xl); ax.minorticks_off()
ax.set_xlabel("Dirichlet concentration α"); ax.set_ylabel("Macro-F1, client view")
ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5)); fig.savefig("fig1_alpha.png"); plt.close(fig)

# Fig. 1: rho sweep
fig, ax = plt.subplots(figsize=(3.5, 2.8))
for m, c, mk in (("fedlitep", "#000000", "o"), ("fedavg_comp", "#2171b5", "^")):
    pts = []
    for rh in ("0.01", "0.05", "0.1", "0.25", "1.0"):
        if rh == "0.1":
            rr = new(m, "0.5")
        else:
            rr = [OLD["rho"][rh][s][m] for s in OLD["rho"][rh]]
        pts.append((rr[0]["uplink"], *ci([r["client"]["f1"] for r in rr]), rh))
    ax.errorbar([p[0] for p in pts], [p[1] for p in pts], yerr=[p[2] for p in pts], color=c, marker=mk, ms=4, capsize=2, label=NM[m])
    if m == "fedlitep":
        for p, yy in zip(pts, (0.80, 0.78, 0.80, 0.78, 0.80)):
            ax.text(p[0] * (1.12 if p[3] == "0.01" else 1.0), yy, f"ρ = {p[3]}", ha="left" if p[3] == "0.01" else "center", fontsize=7)
for m, c, mk in (("fedavg", "#9ecae1", "s"), ("fedper", "#fdae6b", "<")):
    rr = new(m, "0.5"); mu, h = ci([r["client"]["f1"] for r in rr])
    ax.errorbar([rr[0]["uplink"]], [mu], yerr=[h], color=c, marker=mk, ms=5, capsize=2, ls="none", label=NM[m] + " (dense)")
ax.set_xscale("log"); ax.set_xlabel("Uplink per client and round (bytes)"); ax.set_ylabel("Macro-F1, client view")
ax.set_xlim(150, 5e4); ax.set_ylim(0.76, 1.0); ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5)); fig.savefig("fig2_rho.png"); plt.close(fig)

# Fig. 3: rounds
fig, ax = plt.subplots(figsize=(3.5, 2.8))
for m in ("fedavg", "fedprox", "fedavg_comp", "fedper", "ditto", "fedlitep"):
    c, mk, ls = STY[m]; cur = np.mean([r["curve"] for r in new(m, "0.5")], 0)
    ax.plot(np.arange(1, len(cur) + 1), cur, color=c, ls=ls, lw=2 if m == "fedlitep" else 1, label=NM[m])
cen = ci([r["client"]["f1"] for r in new("central", "0.5")])[0]
ax.axhline(cen, color="#7f7f7f", lw=0.8, ls="--", label="Centralized MLP")
ax.set_ylim(0.5, 1.0); ax.set_xlabel("Communication round"); ax.set_ylabel("Macro-F1, client view")
ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5)); fig.savefig("fig3_rounds.png"); plt.close(fig)

# Fig. 4: FedLite-LA tau sweep
TAUS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5]
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
for j, (fn, title) in enumerate((("rev2_ton.json", "TON_IoT"), ("rev2_insdn.json", "InSDN"))):
    R = json.load(open(fn))["runs"]; a = axs[j]
    for al, c, mk in (("0.5", "#2171b5", "o"), ("0.1", "#e6550d", "s")):
        L = [v for k, v in R.items() if k.startswith(f"la2|a={al}|")]
        keys = ["local|0.0|0.1"] + [f"local|{t}|0.01" for t in TAUS[1:]]
        cx = [np.mean([v["grid"][k]["cli"] for v in L]) for k in keys]
        gy = [np.mean([v["grid"][k]["glo"] for v in L]) for k in keys]
        a.plot(cx, gy, "-" + mk, color=c, ms=4, label=f"FedLite-LA, α = {al}")
        for t, x_, y_ in zip(TAUS, cx, gy):
            if t in (0.0, 1.5):
                off = ((0, 8) if al == "0.5" else (4, -13)) if t == 0 else ((-4, -13) if al == "0.5" else (6, -4))
                a.annotate(f"τ = {t:g}", (x_, y_), textcoords="offset points", xytext=off,
                           ha=("center" if al == "0.5" else "left") if t == 0 else ("right" if al == "0.5" else "left"),
                           fontsize=7, color=c)
        fx = [v["grid"]["local|0.25|0.1"] for v in L]
        a.plot(np.mean([g["cli"] for g in fx]), np.mean([g["glo"] for g in fx]), "D", color=c, ms=7, markeredgecolor="black",
               label=f"Fixed τ = 0.25, ε = 0.1, α = {al}")
        P = [v for k, v in R.items() if k.startswith(f"fedlitep|a={al}|")]
        a.plot(np.mean([r["client"]["f1"] for r in P]), np.mean([r["glob"]["f1"] for r in P]), "*", color=c, ms=11,
               markeredgecolor="black", label=f"FedLite-P, α = {al}")
    a.set_xlabel("Macro-F1, client view"); a.set_title(title); a.margins(0.08)
    a.text(-0.18, 1.02, "ab"[j], transform=a.transAxes, fontweight="bold", fontsize=10, va="bottom")
axs[0].set_ylabel("Macro-F1, global view")
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.16, 1, 1)); fig.savefig("fig4_la.png"); plt.close(fig)
print("figures written")
