"""Fourth revision (22 Dec 2026): FedLite-Switch (gate.py) in every setting of the paper.

  python rev4.py --name InSDN  --files Normal_data.csv,OVS.csv,metasploitable-2.csv --time --hostK 8 --out rev4_insdn.json
  python rev4.py --name TONIoT --files train_test_network.csv --hostK 10 --out rev4_ton.json
Settings: Dirichlet alpha = 0.5 and 0.1 (build_fd, seeds 0-4, the same partitions as Tables 2, 4 and 8),
chronological split (InSDN, alpha = 0.5 and 0.1) and host-defined clients (the same splits as Table 15).
One FedLite-PG run per setting and seed (top-k/int8, rho = 0.1, 100 rounds, lambda = 0.5 for round selection),
models kept, then gate.evaluate. Resumable.
"""
import argparse, json, os, time
import numpy as np
import data as D, fl, gate, splits
from run_experiments import build_fd

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True); ap.add_argument("--files", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--seeds", type=int, default=5); ap.add_argument("--time", action="store_true"); ap.add_argument("--hostK", type=int, default=10)
a = ap.parse_args()
cfg = dict(K=20, rounds=100, E=1, lr=1e-3, bs=128, mu=0.01, ditto_lambda=0.1, cw_exp=0.5, cw_cap=10.0,
           tree_depth=10, n_client_eval=500, rho=0.1, lam=0.5)
splits.set_cfg(cfg)
ds = splits.load_aux(a.name, a.files.split(","))
ref = D.load_csv(a.name, a.files.split(","))
assert np.allclose(ref["X"], ds["X"]) and (ref["y"] == ds["y"]).all()
out = json.load(open(a.out)) if os.path.exists(a.out) else {"runs": {}}
t0 = time.time()


def run(key, fd, c, seed):
    if key in out["runs"]:
        return
    r = fl.run_fed("fedlitepg", fd, dict(c, keep_models=True), np.random.default_rng(seed))
    res = gate.evaluate(r["_snap"], fd)
    res["uplink"] = r["uplink"]; res["best_round"] = r["best_round"]
    out["runs"][key] = res
    json.dump(out, open(a.out + ".tmp", "w")); os.replace(a.out + ".tmp", a.out)
    print(key, int(time.time() - t0), "s", round(res["switch|0.01|0.9"]["cli"], 3), round(res["switch|0.01|0.9"]["glo"], 3), flush=True)


for al in (0.5, 0.1):
    for s in range(a.seeds):
        fd, _ = build_fd(ref, s, 20, al, cfg)
        run(f"dir|a={al}|s={s}", fd, cfg, s * 7919 + 101)
if a.time:
    tr, va, te = splits.time_split(ds)
    for al in (0.5, 0.1):
        for s in range(a.seeds):
            run(f"time|a={al}|s={s}", splits.fd_from_split(ds, tr, va, te, s, al), cfg, s * 7919 + 101)
for s in range(a.seeds):
    run(f"host|s={s}", splits.fd_host(ds, s, a.hostK), dict(cfg, K=a.hostK), s * 7919 + 101)
print("DONE", int(time.time() - t0), flush=True)
