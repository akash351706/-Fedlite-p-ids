"""Revision experiments for one dataset: all methods (+ FedLite-PG, + FedLite-LA) at given alpha values,
with optional baseline tuning (FedProx mu, Ditto lambda chosen on client validation F1).
  python revision_run.py --name TONIoT --files a.csv[,b.csv] --alphas 0.5,0.1 --out rev_ton.json
"""
import argparse, json, os, time
import numpy as np
import data as D, fl, la
from run_experiments import build_fd

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True); ap.add_argument("--files", required=True)
ap.add_argument("--alphas", default="0.5,0.1"); ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--rounds", type=int, default=100); ap.add_argument("--out", required=True)
ap.add_argument("--tune", action="store_true"); ap.add_argument("--methods", default="")
a = ap.parse_args()
cfg = dict(K=20, rounds=a.rounds, E=1, lr=1e-3, bs=128, mu=0.01, ditto_lambda=0.1, cw_exp=0.5, cw_cap=10.0,
           tree_depth=10, n_client_eval=500, rho=0.1, lam=0.5)
ds = D.load_csv(a.name, a.files.split(","))
out = json.load(open(a.out)) if os.path.exists(a.out) else {"meta": ds["meta"], "runs": {}}
t0 = time.time()
METHODS = a.methods.split(",") if a.methods else ["local", "fedavg", "fedprox", "fedavg_comp", "fedper", "ditto", "fedlitep", "fedlitepg"]


def strip(r):
    r = dict(r); r.pop("_snap", None); r.pop("curve", None) if False else None; return r


def save(key, val):
    out["runs"][key] = val; json.dump(out, open(a.out, "w")); print(key, int(time.time() - t0), "s", flush=True)


for s in range(a.seeds):
    for al in [float(x) for x in a.alphas.split(",")]:
        fd, _ = build_fd(ds, s, cfg["K"], al, cfg)
        tag = f"a={al}|s={s}"
        if f"central|{tag}" not in out["runs"] and al == 0.5:
            save(f"central|{tag}", fl.run_central(fd, cfg, np.random.default_rng(s * 7919 + 50)))
            save(f"tree|{tag}", fl.run_tree(fd, cfg, s))
        for i, m in enumerate(METHODS):
            key = f"{m}|{tag}"
            if key in out["runs"]:
                continue
            c = dict(cfg, keep_models=(m == "fedavg_comp"))
            r = fl.run_fed(m, fd, c, np.random.default_rng(s * 7919 + i))
            if m == "fedavg_comp":
                lr_ = la.evaluate_la(r["_snap"][0], fd)
                lr_["uplink"] = r["uplink"]; lr_["latency_ms"] = r["latency_ms"]
                save(f"fedlitela|{tag}", lr_)
            save(key, strip(r))
        if a.tune and al == 0.5:
            for mu in (0.001, 0.1):
                key = f"fedprox_mu={mu}|{tag}"
                if key not in out["runs"]:
                    save(key, strip(fl.run_fed("fedprox", fd, dict(cfg, mu=mu), np.random.default_rng(s * 7919 + 2))))
            for lam in (0.01, 1.0):
                key = f"ditto_lam={lam}|{tag}"
                if key not in out["runs"]:
                    save(key, strip(fl.run_fed("ditto", fd, dict(cfg, ditto_lambda=lam), np.random.default_rng(s * 7919 + 5))))
print("DONE", flush=True)
