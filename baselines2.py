"""Additional personalized baselines (revision): FedRep and FedBABU, on the same model and protocol.

FedRep  (Collins et al., ICML 2021): every round each client first trains its private head for E_h epochs with the body
         frozen, then the body for one epoch with the head frozen; only the body is uploaded (dense float32).
FedBABU (Oh et al., ICLR 2022): the head stays at its random initialization during federated training and only the body
         is trained and uploaded; after the last round each client fine-tunes its own copy of the head for E_ft epochs.
"""
import sys, json, os, time, numpy as np
import data as D, fl
from run_experiments import build_fd


def masked(mask):
    def lf(th, g, X, y, cw, d, C):
        fl.loss_grad(th, g, X, y, cw, d, C); g *= mask
    return lf


def run(name, fd, cfg, rng, E_h=2, E_ft=5):
    d, C, K = fd["d"], fd["C"], fd["K"]; nb, nh = fl.sizes(d, C)
    th0 = fl.init_theta(d, C, rng)
    cws = [fl.class_weights(y, C, cfg["cw_exp"], cfg["cw_cap"]) for y in fd["ytr"]]
    nk = np.array([len(y) for y in fd["ytr"]], float)
    mb = np.r_[np.ones(nb), np.zeros(nh)]; mh = 1 - mb
    g = th0[:nb].copy(); head0 = th0[nb:].copy(); heads = [head0.copy() for _ in range(K)]
    best = None
    for t in range(cfg["rounds"]):
        deltas = []
        for k in range(K):
            th = np.concatenate([g, heads[k] if name == "fedrep" else head0])
            if name == "fedrep":
                fl.train_local(th, fd["Xtr"][k], fd["ytr"][k], cws[k], d, C, E_h, cfg["lr"], cfg["bs"], rng, lossfn=masked(mh))
            fl.train_local(th, fd["Xtr"][k], fd["ytr"][k], cws[k], d, C, cfg["E"], cfg["lr"], cfg["bs"], rng, lossfn=masked(mb))
            deltas.append(th[:nb] - g)
            if name == "fedrep":
                heads[k] = th[nb:].copy()
        g = g + (nk[:, None] * np.array(deltas)).sum(0) / nk.sum()
        if name == "fedrep":
            models = [np.concatenate([g, h]) for h in heads]
            vm = fl.eval_client_sets(models, fd["cval"], d, C)["f1"]
            if best is None or vm > best[0]:
                best = (vm, t + 1, [m.copy() for m in models])
    if name == "fedbabu":
        models = []
        for k in range(K):
            th = np.concatenate([g, head0])
            fl.train_local(th, fd["Xtr"][k], fd["ytr"][k], cws[k], d, C, E_ft, cfg["lr"], cfg["bs"], rng, lossfn=masked(mh))
            models.append(th)
        best = (None, cfg["rounds"], models)
    ms = best[2]
    return dict(client=fl.eval_client_sets(ms, fd["ctest"], d, C), glob=fl.eval_global(ms, fd["Xte"], fd["yte"], d, C),
                best_round=best[1], uplink=4 * nb)


if __name__ == "__main__":
    name, files, out = sys.argv[1], sys.argv[2].split(","), sys.argv[3]
    cfg = dict(K=20, rounds=100, E=1, lr=1e-3, bs=128, cw_exp=0.5, cw_cap=10.0, n_client_eval=500, rho=0.1)
    ds = D.load_csv(name, files)
    res = json.load(open(out)) if os.path.exists(out) else {"runs": {}}
    t0 = time.time()
    for s in range(5):
        for al in (0.5, 0.1):
            fd, _ = build_fd(ds, s, 20, al, cfg)
            for i, m in enumerate(("fedrep", "fedbabu")):
                key = f"{m}|a={al}|s={s}"
                if key in res["runs"]:
                    continue
                res["runs"][key] = run(m, fd, cfg, np.random.default_rng(s * 7919 + 20 + i))
                json.dump(res, open(out, "w")); print(key, int(time.time() - t0), flush=True)
    print("DONE")
