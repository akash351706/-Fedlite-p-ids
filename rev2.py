"""Second revision: every run the manuscript reports, re-done with the global view averaged over all 20 clients,
plus Fed-RoD, FedLite-LA tuning rules and priors (la2.py), global-view round selection, 300 rounds at strong skew
and a test without port features. Resumable: results are keyed and saved after every run.
  python rev2.py --name InSDN --files Normal_data.csv,OVS.csv,metasploitable-2.csv --main-seeds 10 --poison --out rev2_insdn.json
  python rev2.py --name TONIoT --files train_test_network.csv --out rev2_ton.json
"""
import argparse, copy, json, os, time
import numpy as np
import data as D, fl, la2, baselines2
from run_experiments import build_fd, MAIN_METHODS

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True); ap.add_argument("--files", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--main-seeds", type=int, default=5); ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--poison", action="store_true"); ap.add_argument("--parts", default="A,B,C,F,D,E")
a = ap.parse_args()
cfg = dict(K=20, rounds=100, E=1, lr=1e-3, bs=128, mu=0.01, ditto_lambda=0.1, cw_exp=0.5, cw_cap=10.0,
           tree_depth=10, n_client_eval=500, rho=0.1, lam=0.5)
ds = D.load_csv(a.name, a.files.split(","))
PORTS = [i for i, f in enumerate(ds["features"]) if f in ("src_port", "dst_port")]
ds_np = dict(ds, X=np.delete(ds["X"], PORTS, axis=1), features=[f for i, f in enumerate(ds["features"]) if i not in PORTS])
out = json.load(open(a.out)) if os.path.exists(a.out) else {"meta": ds["meta"], "dropped_ports": [ds["features"][i] for i in PORTS], "runs": {}}
t0 = time.time()


def save(key, val):
    val = dict(val); val.pop("_snap", None)
    out["runs"][key] = val; json.dump(out, open(a.out + ".tmp", "w")); os.replace(a.out + ".tmp", a.out)
    print(key, int(time.time() - t0), "s", flush=True)


def fed(key, m, fd, c, seed_off):
    if key in out["runs"]:
        return
    r = fl.run_fed(m, fd, dict(c, keep_models=(m == "fedavg_comp")), np.random.default_rng(seed_off))
    if m == "fedavg_comp":
        lk = key.replace("fedavg_comp|", "la2|", 1)
        save(lk, la2.evaluate_all(r["_snap"][0], fd))
    save(key, r)


def block(tag, fd, s, methods, c, extras=()):
    for i, m in enumerate(MAIN_METHODS):
        if m in methods:
            fed(f"{m}|{tag}|s={s}", m, fd, c, s * 7919 + i)
    for m in extras:
        key = f"{m}|{tag}|s={s}"
        if key in out["runs"]:
            continue
        if m == "fedlitepg":
            fed(key, m, fd, c, s * 7919 + 9)
        elif m == "fedrod":
            fed(key, m, fd, c, s * 7919 + 30)
        elif m in ("fedrep", "fedbabu"):
            save(key, baselines2.run(m, fd, c, np.random.default_rng(s * 7919 + 20 + (m == "fedbabu"))))
        elif m == "central":
            save(key, fl.run_central(fd, c, np.random.default_rng(s * 7919 + 50)))
        elif m == "tree":
            save(key, fl.run_tree(fd, c, s))


def poisoned(fd, frac, seed):
    fd2 = copy.copy(fd); fd2["ytr"] = [y.copy() for y in fd["ytr"]]
    m = int(round(frac * fd["K"]))
    mal = np.random.default_rng(seed * 31 + 5).choice(fd["K"], m, replace=False) if m else []
    fd2["honest"] = [k for k in range(fd["K"]) if k not in set(int(x) for x in mal)]
    for k in mal:
        fd2["ytr"][k] = np.where(fd2["ytr"][k] > 0, 0, fd2["ytr"][k])
    return fd2


EXTRAS = ("fedlitepg", "fedrod", "fedrep", "fedbabu")
parts = a.parts.split(",")
# A: main configuration (alpha = 0.5)
if "A" in parts:
    for s in range(a.main_seeds):
        fd, _ = build_fd(ds, s, 20, 0.5, cfg)
        block("a=0.5", fd, s, MAIN_METHODS, cfg, ("central", "tree") + (EXTRAS if s < a.seeds else ()))
# B: strong skew (alpha = 0.1)
if "B" in parts:
    for s in range(a.seeds):
        fd, _ = build_fd(ds, s, 20, 0.1, cfg)
        block("a=0.1", fd, s, MAIN_METHODS, cfg, EXTRAS)
# C: FedProx mu and Ditto lambda
if "C" in parts:
    for s in range(a.seeds):
        fd, _ = build_fd(ds, s, 20, 0.5, cfg)
        for mu in (0.001, 0.1):
            fed(f"fedprox_mu={mu}|a=0.5|s={s}", "fedprox", fd, dict(cfg, mu=mu), s * 7919 + 2)
        for lam in (0.01, 1.0):
            fed(f"ditto_lam={lam}|a=0.5|s={s}", "ditto", fd, dict(cfg, ditto_lambda=lam), s * 7919 + 5)
# F: without port features
if "F" in parts:
    for s in range(a.seeds):
        for al in (0.5, 0.1):
            fd, _ = build_fd(ds_np, s, 20, al, cfg)
            for i, m in enumerate(MAIN_METHODS):
                if m in ("fedavg", "fedavg_comp", "fedlitep"):
                    fed(f"noport_{m}|a={al}|s={s}", m, fd, cfg, s * 7919 + i)
# D: label flipping (InSDN)
if "D" in parts and a.poison:
    for s in range(a.seeds):
        fd, _ = build_fd(ds, s, 20, 0.5, cfg)
        for frac in (0.0, 0.1, 0.2):
            fdp = poisoned(fd, frac, s)
            for nm, meth, agg in (("fedavg", "fedavg", "mean"), ("fedavg_trim", "fedavg", "trim"),
                                  ("fedlitep", "fedlitep", "mean"), ("fedlitep_trim", "fedlitep", "trim")):
                key = f"poison|{nm}|frac={frac}|s={s}"
                if key not in out["runs"]:
                    save(key, fl.run_fed(meth, fdp, cfg, np.random.default_rng(s * 7919 + 3), agg=agg))
# E: 300 rounds
if "E" in parts:
    c3 = dict(cfg, rounds=300)
    for al in (0.5, 0.1):
        for s in range(a.seeds):
            fd, _ = build_fd(ds, s, 20, al, cfg)
            for i, m in enumerate(MAIN_METHODS):
                if m in ("fedavg", "fedavg_comp", "fedper", "ditto", "fedlitep"):
                    fed(f"r300_{m}|a={al}|s={s}", m, fd, c3, s * 7919 + i)
print("DONE", int(time.time() - t0), flush=True)
