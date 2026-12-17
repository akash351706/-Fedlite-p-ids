"""Third revision (16 Dec 2026), answering the review of 16 Dec 2026.

  python rev3.py --name InSDN  --files Normal_data.csv,OVS.csv,metasploitable-2.csv --time --out rev3_insdn.json
  python rev3.py --name TONIoT --files train_test_network.csv --out rev3_ton.json

Parts
  ditto1   Ditto with lambda = 1 (and 0.01) at alpha = 0.1, 5 seeds (lambda = 1 was best at alpha = 0.5)
  time     chronological split (InSDN only: TON_IoT's network file has no timestamps). Within each class the earliest
           70 % of flows train, the next 10 % validate and the latest 20 % test, so flows of one attack session
           rarely fall on both sides. Dirichlet partition of the training flows as before, alpha = 0.5 and 0.1.
  host     natural clients: one client per destination host (the K-1 hosts with most flows, the rest pooled in one
           client), random stratified 70/10/20 split, and the client view uses each client's OWN held-out flows
           (up to 500, drawn without replacement) instead of the pooled test set resampled by label proportions.
Methods in time and host: local, FedAvg, FedAvg + top-k/int8 (with FedLite-LA on its snapshot), FedPer, Ditto,
FedLite-P, Fed-RoD. Same hyper-parameters as Table 1. Resumable.
"""
import argparse, json, os, time
import numpy as np
import pandas as pd
import data as D, fl, la2
from run_experiments import build_fd

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True); ap.add_argument("--files", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--seeds", type=int, default=5); ap.add_argument("--time", action="store_true")
ap.add_argument("--hostK", type=int, default=10); ap.add_argument("--parts", default="ditto1,time,host")
a = ap.parse_args()
cfg = dict(K=20, rounds=100, E=1, lr=1e-3, bs=128, mu=0.01, ditto_lambda=0.1, cw_exp=0.5, cw_cap=10.0,
           tree_depth=10, n_client_eval=500, rho=0.1, lam=0.5)
METHODS = ["local", "fedavg", "fedavg_comp", "fedper", "ditto", "fedlitep", "fedrod"]


def parse_ts(col):
    """InSDN stores two timestamp formats: '27/12/2019 13:58' and '31/12/2019 02:25:57 PM' (day first)."""
    t = pd.to_datetime(col, format="%d/%m/%Y %H:%M", errors="coerce")
    t2 = pd.to_datetime(col, format="%d/%m/%Y %I:%M:%S %p", errors="coerce")
    return t.fillna(t2)


def load_aux(name, paths, max_per_class=20000, min_class=30, seed=0):
    """data.load_csv, step for step, but carrying the destination host and the timestamp along with each row."""
    df = pd.concat([pd.read_csv(p, low_memory=False) for p in paths], ignore_index=True)
    cols = [D.norm(c) for c in df.columns]
    df.columns = [D.ALIASES.get(c, c) for c in cols]
    df = df.loc[:, ~pd.Index(df.columns).duplicated()]
    lab = next(c for c in D.LABEL_PRIORITY if c in df.columns and (df[c].dtype == object or pd.api.types.is_string_dtype(df[c])))
    y = df[lab].astype(str).map(D.unify_label).to_numpy()
    feat = [c for c in df.columns if c not in D.LABEL_PRIORITY and not D.DROP_COL.search(c)]
    X = df[feat].apply(pd.to_numeric, errors="coerce")
    X = X.loc[:, X.notna().mean() > 0.5].replace([np.inf, -np.inf], np.nan)
    aux = pd.DataFrame({"host": df["dst_ip"].astype(str),
                        "ts": parse_ts(df["timestamp"]) if "timestamp" in df.columns else pd.NaT, "row": np.arange(len(df))})
    keep = (y >= 0) & X.notna().all(axis=1).to_numpy()
    X, y, aux = X[keep].reset_index(drop=True), y[keep], aux[keep].reset_index(drop=True)
    d = X.copy(); d["__y"] = y; mask = ~d.duplicated().to_numpy()
    X, y, aux = X[mask].reset_index(drop=True), y[mask], aux[mask].reset_index(drop=True)
    rng = np.random.default_rng(seed); sel = []
    for c in range(D.C):
        idx = np.where(y == c)[0]
        if len(idx) < min_class:
            continue
        if len(idx) > max_per_class:
            idx = rng.choice(idx, max_per_class, replace=False)
        sel.append(idx)
    sel = np.sort(np.concatenate(sel))
    return dict(X=X.iloc[sel].to_numpy(np.float64), y=y[sel], features=list(X.columns), aux=aux.iloc[sel].reset_index(drop=True))


def time_split(ds, fr=(0.7, 0.1, 0.2)):
    tr, va, te = [], [], []
    ts = ds["aux"]["ts"]; row = ds["aux"]["row"].to_numpy()
    key = ts.to_numpy().astype("datetime64[s]").astype(np.int64)
    for c in range(D.C):
        idx = np.where(ds["y"] == c)[0]
        if len(idx) == 0:
            continue
        idx = idx[np.lexsort((row[idx], key[idx]))]          # by time, then by file order inside a minute
        n = len(idx); i1 = int(round(fr[0] * n)); i2 = i1 + max(1, int(round(fr[1] * n)))
        tr += idx[:i1].tolist(); va += idx[i1:i2].tolist(); te += idx[i2:].tolist()
    return np.array(tr), np.array(va), np.array(te)


def fd_from_split(ds, tr, va, te, seed, alpha, K=20):
    """build_fd with a given split (Dirichlet clients, client sets resampled by label proportions as in the paper)."""
    prep = D.Prep().fit(ds["X"][tr])
    Xtr, Xva, Xte = prep(ds["X"][tr]), prep(ds["X"][va]), prep(ds["X"][te])
    ytr, yva, yte = ds["y"][tr], ds["y"][va], ds["y"][te]
    parts = D.dirichlet_partition(ytr, K, alpha, np.random.default_rng(seed * 131 + 7))
    erng = np.random.default_rng(seed * 977 + 3); cval, ctest = [], []
    for p in parts:
        props = np.bincount(ytr[p], minlength=D.C).astype(float); props /= props.sum()
        cval.append(D.client_eval_set(yva, Xva, props, erng, cfg["n_client_eval"]))
        ctest.append(D.client_eval_set(yte, Xte, props, erng, cfg["n_client_eval"]))
    return dict(d=Xtr.shape[1], C=D.C, K=K, Xtr=[Xtr[p] for p in parts], ytr=[ytr[p] for p in parts], Xva=Xva, yva=yva,
                Xtr_all=Xtr, ytr_all=ytr, Xte=Xte, yte=yte, cval=cval, ctest=ctest, client_sizes=[int(len(p)) for p in parts])


def fd_host(ds, seed, K):
    """Natural clients by destination host; client view on each client's own held-out flows."""
    rng = np.random.default_rng(seed)
    tr, va, te = D.split(ds["y"], rng)
    host = ds["aux"]["host"].to_numpy()
    top = pd.Series(host).value_counts().index[:K - 1].tolist()
    cid = np.array([top.index(h) if h in top else K - 1 for h in host])
    prep = D.Prep().fit(ds["X"][tr])
    Z = prep(ds["X"]); y = ds["y"]
    erng = np.random.default_rng(seed * 977 + 3)

    def own(idx, k, n=cfg["n_client_eval"]):
        i = idx[cid[idx] == k]
        if len(i) > n:
            i = erng.choice(i, n, replace=False)
        return Z[i], y[i]
    Xtr, ytr = [], []
    for k in range(K):
        i = tr[cid[tr] == k]; Xtr.append(Z[i]); ytr.append(y[i])
    cval = [own(va, k) for k in range(K)]; ctest = [own(te, k) for k in range(K)]
    return dict(d=Z.shape[1], C=D.C, K=K, Xtr=Xtr, ytr=ytr, Xva=Z[va], yva=y[va], Xtr_all=Z[tr], ytr_all=y[tr],
                Xte=Z[te], yte=y[te], cval=cval, ctest=ctest, client_sizes=[int(len(v)) for v in ytr],
                hosts=top + ["other"],
                client_classes=[np.bincount(v, minlength=D.C).tolist() for v in ytr])


ds = load_aux(a.name, a.files.split(","))
ref = D.load_csv(a.name, a.files.split(","))
assert np.allclose(ref["X"], ds["X"]) and (ref["y"] == ds["y"]).all(), "aux loader differs from data.load_csv"
out = json.load(open(a.out)) if os.path.exists(a.out) else {"runs": {}, "info": {}}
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
        save(key.replace("fedavg_comp|", "la2|", 1), la2.evaluate_all(r["_snap"][0], fd))
    save(key, r)


parts = a.parts.split(",")
if "ditto1" in parts:
    for s in range(a.seeds):
        fd, _ = build_fd(ref, s, 20, 0.1, cfg)
        for lam in (1.0, 0.01):
            fed(f"ditto_lam={lam}|a=0.1|s={s}", "ditto", fd, dict(cfg, ditto_lambda=lam), s * 7919 + 5)
if "time" in parts and a.time:
    tr, va, te = time_split(ds)
    out["info"]["time_split"] = dict(n=[len(tr), len(va), len(te)],
                                     train_end=str(ds["aux"]["ts"].iloc[tr].max()), test_start=str(ds["aux"]["ts"].iloc[te].min()))
    for al in (0.5, 0.1):
        for s in range(a.seeds):
            fd = fd_from_split(ds, tr, va, te, s, al)
            for i, m in enumerate(METHODS):
                fed(f"time_{m}|a={al}|s={s}", m, fd, cfg, s * 7919 + i)
if "host" in parts:
    for s in range(a.seeds):
        fd = fd_host(ds, s, a.hostK)
        out["info"]["host"] = dict(hosts=fd["hosts"], sizes=fd["client_sizes"], classes=fd["client_classes"])
        for i, m in enumerate(METHODS):
            fed(f"host_{m}|s={s}", m, fd, dict(cfg, K=a.hostK), s * 7919 + i)
print("DONE", int(time.time() - t0), flush=True)
