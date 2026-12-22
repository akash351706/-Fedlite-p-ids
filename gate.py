"""FedLite-Switch: per-flow choice between the shared (global) head and the private (local) head of FedLite-PG.

Each client keeps the dual-head model of FedLite-PG: a shared body and a shared head, both aggregated with top-k/int8
updates, plus a private head that is never uploaded. For a flow x the shared head predicts g(x). If g(x) is a class
that the client has seen in training with share at least eps (its local prior pi_k[g] >= eps), the flow looks like the
client's own traffic and the private head decides; otherwise the shared head's prediction is used. No extra upload, one
parameter (eps), and the switch needs only the client's own label counts.
"""
import numpy as np
import fl

EPS = [0.001, 0.01, 0.05]
CONF = [0.0, 0.5, 0.7, 0.9, 0.99]


def softmax(z):
    z = z - z.max(1, keepdims=True); p = np.exp(z); return p / p.sum(1, keepdims=True)


def heads(th, X, d, C):
    nb, nh = fl.sizes(d, C)
    W1, b1, W2, b2, W3g, b3g = fl.views(th, d, C)
    a2 = np.maximum(np.maximum(X @ W1 + b1, 0) @ W2 + b2, 0)
    hl = th[nb + nh:]
    zg = a2 @ W3g + b3g
    zl = a2 @ hl[:fl.H2 * C].reshape(fl.H2, C) + hl[fl.H2 * C:]
    return zg, zl


def switch_pred(zg, zl, pi, eps, conf):
    """Private head unless the shared head puts probability >= conf on classes the client has (almost) never seen
    (local share < eps); conf = 0 reduces to: shared head if its top class is unseen."""
    pg = softmax(zg); unseen = pi < max(eps, 1e-12)
    if conf <= 0:
        use_shared = unseen[pg.argmax(1)]
    else:
        use_shared = pg[:, unseen].sum(1) >= conf
    return np.where(use_shared, zg.argmax(1), zl.argmax(1)), ~use_shared


def _scores(H, ys, Hg, yg, pis, fn, C):
    cli = fl.metrics(np.concatenate(ys), np.concatenate([fn(zg, zl, pi)[0] for (zg, zl), pi in zip(H, pis)]), C)
    gm = [fl.metrics(yg, fn(zg, zl, pi)[0], C) for (zg, zl), pi in zip(Hg, pis)]
    return cli, gm


def evaluate(models, fd):
    d, C, K = fd["d"], fd["C"], fd["K"]
    pis = []
    for y in fd["ytr"]:
        c = np.bincount(y, minlength=C).astype(float); pis.append(c / max(c.sum(), 1))
    HT = [heads(th, X, d, C) for th, (X, _) in zip(models, fd["ctest"])]; yct = [y for _, y in fd["ctest"]]
    HV = [heads(th, X, d, C) for th, (X, _) in zip(models, fd["cval"])]; ycv = [y for _, y in fd["cval"]]
    HG = [heads(th, fd["Xte"], d, C) for th in models]
    HGV = [heads(th, fd["Xva"], d, C) for th in models]
    rules = {"shared": lambda zg, zl, pi: (zg.argmax(1), None), "private": lambda zg, zl, pi: (zl.argmax(1), None)}
    for eps in EPS:
        for conf in CONF:
            rules[f"switch|{eps}|{conf}"] = (lambda e, c: (lambda zg, zl, pi: switch_pred(zg, zl, pi, e, c)))(eps, conf)
    out = {}
    for nm, fn in rules.items():
        cli, gm = _scores(HT, yct, HG, fd["yte"], pis, fn, C)
        vcli, vgm = _scores(HV, ycv, HGV, fd["yva"], pis, fn, C)
        e = dict(cli=cli["f1"], cli_far=cli["far"], glo=float(np.mean([m["f1"] for m in gm])),
                 glo_far=float(np.nanmean([m["far"] for m in gm])), glo_far_list=[float(m["far"]) for m in gm],
                 glo_recall=np.nanmean([m["recall"] for m in gm], 0).tolist(),
                 val_cli=vcli["f1"], val_glo=float(np.mean([m["f1"] for m in vgm])))
        if nm.startswith("switch"):
            e["private_share_client"] = float(np.mean(np.concatenate([fn(zg, zl, pi)[1] for (zg, zl), pi in zip(HT, pis)])))
            e["private_share_global"] = float(np.mean([fn(zg, zl, pi)[1].mean() for (zg, zl), pi in zip(HG, pis)]))
        out[nm] = e
    return out
