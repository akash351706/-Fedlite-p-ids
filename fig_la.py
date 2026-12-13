import json, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
S = json.load(open("summary_rev.json"))
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.7))
for j, (ds, ttl) in enumerate((("TON", "(a) TON_IoT"), ("InSDN", "(b) InSDN"))):
    a = ax[j]
    for al, mk, c in (("0.5", "o", "#1f77b4"), ("0.1", "s", "#d62728")):
        sw = S[ds][f"fedlitela|{al}"]["sweep"]; ts = sorted(sw, key=float)
        cx = [sw[t]["client"] for t in ts]; gy = [sw[t]["glob"] for t in ts]
        a.plot(cx, gy, "-" + mk, c=c, label=f"FedLite-LA, α = {al}")
        for t, x, y in zip(ts, cx, gy):
            a.annotate(f"τ={t}", (x, y), fontsize=7, xytext=(3, 3), textcoords="offset points")
        if f"fedlitep|{al}" in S[ds]:
            p = S[ds][f"fedlitep|{al}"]; a.scatter(p["client"][0], p["glob"][0], marker="*", s=140, c=c, edgecolor="k", zorder=5, label=f"FedLite-P, α = {al}")
    a.set_xlabel("Macro-F1, client view"); a.set_ylabel("Macro-F1, global view"); a.set_title(ttl, fontsize=10); a.grid(alpha=.3)
    a.legend(fontsize=7, loc="lower left")
plt.tight_layout(); plt.savefig("fig4_la.png", dpi=200)
