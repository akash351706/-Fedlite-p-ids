"""FedLite-LA, revision 2: tuning rules a node can use, and corrected priors.

The shared compressed model g (FedAvg + top-k/int8) is trained once; personalization is a per-client logit bias
    b_k = tau * log( max(pi_k, eps) / pi_ref )
added at inference. Three priors:
    local : pi_ref = 1                       (original FedLite-LA, Eq. 3 of the first version)
    corr  : pi_ref = pi_global               (ratio of priors; needs the aggregated label counts once)
    eff   : pi_ref = pi_eff                  (global prior re-weighted by the class weights used in training)
Selection rules for (tau, eps):
    pooled  : mean of client-view and global-view macro-F1 on the pooled validation split (first version)
    fedcv   : client-view validation macro-F1 only; each node reports one F1 per grid point (24 scalars) and the
              server picks the best mean, so only node-held data are used
    pernode : each node picks the grid point with the best macro-F1 on its own validation flows
    fixed   : one setting for all nodes, chosen afterwards on the other dataset (analysis script, from 'grid')
All grid points are evaluated on the test split as well and stored, so any rule can be scored afterwards.
"""
import numpy as np
import fl

TAUS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5]
EPSS = [1e-1, 3e-2, 1e-2, 1e-3]
GRID = [(t, e) for t in TAUS for e in EPSS if not (t == 0 and e != EPSS[0])]


def priors(fd):
    C = fd["C"]
    pis = []
    for y in fd["ytr"]:
        p = np.bincount(y, minlength=C).astype(float); pis.append(p / p.sum())
    cnt = np.bincount(np.concatenate(fd["ytr"]), minlength=C).astype(float)
    pg = cnt / cnt.sum()
    eff = np.zeros(C)
    for y in fd["ytr"]:
        cw = fl.class_weights(y, C, 0.5, 10.0); n = np.bincount(y, minlength=C)
        eff += n * cw
    eff /= eff.sum()
    fl_ = lambda v: np.maximum(v, 1e-12)
    return pis, {"local": np.ones(C), "corr": fl_(pg), "eff": fl_(eff)}


def evaluate_all(g, fd):
    d, C, K = fd["d"], fd["C"], fd["K"]
    pis, refs = priors(fd)
    Zva = fl.logits(g, fd["Xva"], d, C); Zte = fl.logits(g, fd["Xte"], d, C)
    Zcv = [fl.logits(g, X, d, C) for X, _ in fd["cval"]]; ycv = [y for _, y in fd["cval"]]
    Zct = [fl.logits(g, X, d, C) for X, _ in fd["ctest"]]; yct = [y for _, y in fd["ctest"]]
    out = {"grid": {}}
    bias_store = {}
    for pr, ref in refs.items():
        for (tau, eps) in GRID:
            B = [tau * np.log(np.maximum(pi, eps) / ref) for pi in pis]
            bias_store[(pr, tau, eps)] = B
            cv = fl.metrics(np.concatenate(ycv), np.concatenate([(Z + b).argmax(1) for Z, b in zip(Zcv, B)]), C)
            ct = fl.metrics(np.concatenate(yct), np.concatenate([(Z + b).argmax(1) for Z, b in zip(Zct, B)]), C)
            gv = [fl.metrics(fd["yva"], (Zva + b).argmax(1), C) for b in B]
            gt = [fl.metrics(fd["yte"], (Zte + b).argmax(1), C) for b in B]
            node = [fl.metrics(y, (Z + b).argmax(1), C)["f1"] for Z, b, y in zip(Zcv, B, ycv)]
            out["grid"][f"{pr}|{tau}|{eps}"] = dict(
                val_cli=cv["f1"], val_glo=float(np.mean([m["f1"] for m in gv])), val_node=node,
                cli=ct["f1"], cli_far=ct["far"], glo=float(np.mean([m["f1"] for m in gt])),
                glo_far=float(np.nanmean([m["far"] for m in gt])), glo_acc=float(np.mean([m["acc"] for m in gt])))
    # selection rules that need no other dataset
    for pr in refs:
        keys = [k for k in out["grid"] if k.startswith(pr + "|")]
        G = out["grid"]
        kp = max(keys, key=lambda k: 0.5 * (G[k]["val_cli"] + G[k]["val_glo"]))
        kf = max(keys, key=lambda k: G[k]["val_cli"])
        out[f"{pr}|pooled"] = dict(sel=kp, **{m: G[kp][m] for m in ("cli", "cli_far", "glo", "glo_far", "glo_acc")})
        out[f"{pr}|fedcv"] = dict(sel=kf, **{m: G[kf][m] for m in ("cli", "cli_far", "glo", "glo_far", "glo_acc")})
        # per-node choice
        Bk, chosen = [], []
        for k in range(K):
            kk = max(keys, key=lambda q: (G[q]["val_node"][k], -float(q.split("|")[1])))
            _, t_, e_ = kk.split("|"); chosen.append(kk)
            Bk.append(bias_store[(pr, float(t_), float(e_))][k])
        ct = fl.metrics(np.concatenate(yct), np.concatenate([(Z + b).argmax(1) for Z, b in zip(Zct, Bk)]), C)
        gt = [fl.metrics(fd["yte"], (Zte + b).argmax(1), C) for b in Bk]
        out[f"{pr}|pernode"] = dict(sel=chosen, cli=ct["f1"], cli_far=ct["far"],
                                    glo=float(np.mean([m["f1"] for m in gt])),
                                    glo_far=float(np.nanmean([m["far"] for m in gt])),
                                    glo_acc=float(np.mean([m["acc"] for m in gt])))
    return out
