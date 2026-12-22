"""Split builders of rev3.py (chronological split, host-defined clients), importable. cfg must be passed via set_cfg."""
import numpy as np
import pandas as pd
import data as D
cfg = dict(n_client_eval=500)


def set_cfg(c):
    cfg.update(c)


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
