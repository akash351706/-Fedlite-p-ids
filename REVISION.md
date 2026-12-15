# Revision experiments (Dec 2026)

New scripts and raw results added for the revised manuscript.

**Changed files:** `fl.py` (optional model snapshot, federation-wide class weights, uniform aggregation; all off by default, so earlier results are unchanged) and `run_experiments.py` (global validation split passed to the experiments).

**New method:** `la.py` implements FedLite-LA (prior-floored client-side logit adjustment, Section 4.6).

| Manuscript section | Command | Raw result |
|---|---|---|
| 6.8-6.10 TON_IoT, FedLite-LA, tuned FedProx/Ditto | `python3 revision_run.py --name TONIoT --files train_test_network.csv --alphas 0.5,0.1 --tune --out rev_ton.json` | `rev_ton.json` |
| 6.9-6.10 InSDN, FedLite-LA, tuning | `python3 revision_run.py --name InSDN --files Normal_data.csv,OVS.csv,metasploitable-2.csv --alphas 0.5,0.1 --methods fedavg_comp --tune --out rev_insdn.json` | `rev_insdn.json` |
| 6.11 300-round runs | same as above with `--alphas 0.5 --rounds 300 --methods fedavg,fedavg_comp,fedper,ditto,fedlitep --out conv_ton.json` (or `conv_insdn.json`) | `conv_ton.json`, `conv_insdn.json`, `summary_conv.json` |
| 6.12 FedRep and FedBABU | `python3 baselines2.py TONIoT train_test_network.csv b2_ton.json` (likewise for InSDN) | `b2_ton.json`, `b2_insdn.json` |
| 6.9 rare-class test | `python3 quick_rare.py` | printed output |

Summaries: `python3 analyze_rev.py` (writes `summary_rev.json`); Fig. 4: `python3 fig_la.py`.

**Datasets (not included, download them yourself):**
- InSDN: http://aseados.ucd.ie/datasets/SDN/ (`InSDN_DatasetCSV.zip`)
- TON_IoT network train-test file: https://research.unsw.edu.au/projects/toniot-datasets (`train_test_network.csv`)

## Second revision (15 Dec 2026)

- **Global view over all 20 clients** (was the first ten): `fl.eval_global` now averages over every client model. All tables were rerun.
- **Round selection on the global view** recorded for every run (`selg` in the results; Table 14).
- **Fed-RoD** baseline (linear variant, `fedrod` in `fl.py`).
- **FedLite-LA tuning rules and priors** (`la2.py`): fixed setting transferred between datasets, pooled validation, node-held validation (federated or per node); local prior, ratio of priors, class-weighted prior. Every grid point is scored on the test split as well, so any rule can be re-scored.
- **No port features**, **300 rounds at alpha = 0.5 and 0.1**, **ten runs** for the main InSDN configuration.

| Command | Raw result |
|---|---|
| `python3 rev2.py --name InSDN --files Normal_data.csv,OVS.csv,metasploitable-2.csv --main-seeds 10 --poison --out rev2_insdn.json` | `rev2_insdn.json` |
| `python3 rev2.py --name TONIoT --files train_test_network.csv --out rev2_ton.json` | `rev2_ton.json` |

Summaries: `python3 analyze_rev2.py` then `python3 tables_rev2.py` (writes `summary_rev2.json`, `tables_rev2.json`). Figures 1-4: `python3 fig_rev2.py`.
Columns for alpha = 1 and infinity (Table 4) and the rho sweep (Table 3) are client-view results from `sweeps100_raw.json`, which the change to the global view does not affect.
