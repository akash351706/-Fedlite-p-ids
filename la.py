"""FedLite-LA: shared compressed model + client-side, prior-floored logit adjustment (revision).

Every client keeps the shared body AND head (trained exactly as FedAvg + top-k/int8) and personalizes only
at inference, by adding  tau * log(max(pi_k, eps))  to the logits, where pi_k is the client's own training
class distribution. Nothing extra is uploaded, nothing is trained locally, and eps puts a floor under classes
the client has rarely or never seen, so their decision regions are shrunk but not erased.
(tau, eps) is chosen on validation data only, by the mean of client-view and global-view validation macro-F1.
"""
import numpy as np
import fl

TAUS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5]
EPSS = [1e-1, 3e-2, 1e-2, 1e-3]


def prior_bias(y, C, tau, eps):
    p = np.bincount(y, minlength=C).astype(float); p /= p.sum()
    return tau * np.log(np.maximum(p, eps))


def pf_la(model, X, d, C):
    th, bias = model
    return (fl.logits(th, X, d, C) + bias).argmax(1)


def models_for(g, fd, tau, eps):
    C = fd["C"]
    return [(g, prior_bias(y, C, tau, eps)) for y in fd["ytr"]]


def evaluate_la(g, fd, n_glob=10):
    d, C = fd["d"], fd["C"]
    grid = {}
    for tau in TAUS:
        for eps in EPSS:
            if tau == 0 and eps != EPSS[0]:
                continue
            ms = models_for(g, fd, tau, eps)
            v_cli = fl.eval_client_sets(ms, fd["cval"], d, C, pf_la)["f1"]
            v_glo = fl.eval_global(ms, fd["Xva"], fd["yva"], d, C, n_clients=n_glob, pf=pf_la)["f1"]
            grid[(tau, eps)] = (v_cli, v_glo)
    sel = max(grid, key=lambda k: 0.5 * (grid[k][0] + grid[k][1]))
    tau, eps = sel
    ms = models_for(g, fd, tau, eps)
    out = dict(tau=tau, eps=eps, client=fl.eval_client_sets(ms, fd["ctest"], d, C, pf_la),
               glob=fl.eval_global(ms, fd["Xte"], fd["yte"], d, C, n_clients=n_glob, pf=pf_la),
               val={f"{k[0]}|{k[1]}": v for k, v in grid.items()})
    # test-set sensitivity (reported as such, not used for selection)
    out["sweep"] = {}
    for t_ in TAUS:
        for e_ in (1e-2,):
            m_ = models_for(g, fd, t_, e_)
            out["sweep"][str(t_)] = dict(client=fl.eval_client_sets(m_, fd["ctest"], d, C, pf_la)["f1"],
                                         glob=fl.eval_global(m_, fd["Xte"], fd["yte"], d, C, pf=pf_la)["f1"],
                                         far=fl.eval_global(m_, fd["Xte"], fd["yte"], d, C, pf=pf_la)["far"])
    return out
