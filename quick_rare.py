import sys, numpy as np, json, data as D, fl, la
from run_experiments import build_fd
from multiprocessing import Pool
Dd="/home/claude/data/insdn/"
ds=D.load_csv("InSDN",[Dd+"Normal_data.csv",Dd+"OVS.csv",Dd+"metasploitable-2.csv"])
base=dict(K=20, rounds=100, E=1, lr=1e-3, bs=128, mu=0.01, ditto_lambda=0.1, cw_exp=0.5, cw_cap=10.0, tree_depth=10, n_client_eval=500, rho=0.1, lam=0.5, keep_models=True)
V={"local_sqrt":{}, "glob_0.5":dict(cw_global=True,cwg_exp=0.5,cwg_cap=100.0), "glob_1":dict(cw_global=True,cwg_exp=1.0,cwg_cap=100.0),
   "glob_1_unif":dict(cw_global=True,cwg_exp=1.0,cwg_cap=100.0,agg_uniform=True)}
def job(a):
    v,s=a; fd,_=build_fd(ds,s,20,0.1,base)
    r=fl.run_fed("fedavg_comp",fd,dict(base,**V[v]),np.random.default_rng(s*7919))
    L=la.evaluate_la(r["_snap"][0],fd)
    return v,s,r["client"]["f1"],r["glob"]["f1"],L["client"]["f1"],L["glob"]["f1"],[round(x,2) for x in r["glob"]["recall"]]
with Pool(2) as p:
    for o in p.imap(job,[(v,s) for v in V for s in (0,1)]): print(o,flush=True)
