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

## Third revision (17 Dec 2026)

Answers an internal review of 16 Dec 2026. The paper is now framed as a two-view measurement study.

| Paper item | Script | Raw results |
|---|---|---|
| Table 10, Ditto rows at alpha = 0.1 (lambda = 0.01, 1) | `rev3.py` part `ditto1` | `rev3_insdn.json`, `rev3_ton.json` |
| Section 6.14 / Table 15, chronological split (InSDN) | `rev3.py --time` part `time` | `rev3_insdn.json` (`time_*` keys) |
| Section 6.14 / Table 15, clients defined by destination host | `rev3.py` part `host` (`--hostK 8` InSDN, `10` TON_IoT) | `rev3_*.json` (`host_*` keys) |
| Section 6.1, equivalence test (TOST, margin 0.01) | `analyze_rev3.py` | `summary_rev3.json` (`equiv`) |
| Section 6.7, rounds and bytes to 95% of the centralized score | `analyze_rev3.py` | `summary_rev3.json` (`bytes`) |
| Median (range) false-alarm rates in Tables 2, 4, 6, 8, 11, 12, 15 | `analyze_rev3.py` | `far_rev3.json` |
| Figs. 1 and 4 (label positions fixed) | `fig_rev2.py` | `rev2_*.json`, `sweeps100_raw.json` |

Commands:
```
python rev3.py --name InSDN --files DATA/Normal_data.csv,DATA/OVS.csv,DATA/metasploitable-2.csv --time --hostK 8 --out rev3_insdn.json
python rev3.py --name TONIoT --files DATA/train_test_network.csv --hostK 10 --out rev3_ton.json
python analyze_rev3.py
```
`rev3.py` checks that its loader returns exactly the flows of `data.load_csv`. The second-revision scripts (`rev2.py`, `la2.py`, `analyze_rev2.py`, `tables_rev2.py`) produce all other tables.

## Fourth revision (22 Dec 2026): FedLite-Switch

| Paper item | Script | Raw results |
|---|---|---|
| Section 4.7, Eq. (5): FedLite-Switch | `gate.py` | - |
| Section 6.15 / Table 16 | `rev4.py` (FedLite-PG runs with models kept, then `gate.evaluate`) | `rev4_insdn.json`, `rev4_ton.json` |
| Choice of eps = 0.01, kappa = 0.7 (InSDN validation, alpha = 0.5) and all summaries | `analyze_rev4.py` | `summary_rev4.json` |

`splits.py` holds the chronological and host split builders of `rev3.py` in importable form.
```
python rev4.py --name InSDN --files DATA/Normal_data.csv,DATA/OVS.csv,DATA/metasploitable-2.csv --time --hostK 8 --out rev4_insdn.json
python rev4.py --name TONIoT --files DATA/train_test_network.csv --hostK 10 --out rev4_ton.json
python analyze_rev4.py
```
