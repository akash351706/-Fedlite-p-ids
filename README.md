# FedLite-P: personalization versus network-wide detection in federated intrusion detection for IoT

Code and raw results for the paper *"Personalization versus Network-Wide Detection in Communication-Efficient Federated Intrusion Detection for IoT: A Two-View Measurement Study"* (Akash B, A. Asha; submitted).

The study scores every method on two views: the **client view** (traffic resembling each node's own) and the **global view** (traffic of the whole network). Datasets: InSDN and TON_IoT. **[REVISION.md](REVISION.md)** maps every table and figure of the paper to the script and raw result file that produce it.

The code is plain Python (NumPy, SciPy, pandas, scikit-learn, matplotlib). No GPU is needed.

## Main results (InSDN, alpha = 0.5, rho = 0.1, T = 100, mean ± 95% interval over ten runs)

| Method | Client view macro-F1 | Global view macro-F1 | Global false-alarm rate, median (range) | Uplink (bytes/client/round) |
|---|---|---|---|---|
| Centralized MLP | 0.986 ± 0.005 | 0.982 ± 0.004 | 0.001 (0.001–0.002) | n/a |
| FedAvg | 0.935 ± 0.013 | 0.937 ± 0.009 | 0.002 (0.001–0.003) | 29,592 |
| FedAvg + top-k/int8 | 0.935 ± 0.017 | 0.934 ± 0.014 | 0.002 (0.001–0.003) | 2,224 |
| FedPer | 0.938 ± 0.012 | 0.738 ± 0.029 | 0.012 (0.004–0.145) | 28,800 |
| FedLite-P | 0.934 ± 0.011 | 0.734 ± 0.030 | 0.018 (0.004–0.167) | 2,164 |

Compression cuts the uplink about 13-fold and is equivalent to dense updates within 0.01 macro-F1 on the client view at moderate skew. Private heads (FedPer, FedLite-P) lose much of the global view. **FedLite-Switch** (`gate.py`) sends each flow to a private or a shared head and keeps most of both: on InSDN under strong skew (alpha = 0.1) it reaches 0.880 on the client view (shared head 0.720) and 0.752 on the global view (private head 0.344). See the paper for TON_IoT, strong skew, chronological and host-based splits, Fed-RoD, FedRep, FedBABU, Ditto, FedLite-LA and the other experiments.

## Figures

<p align="center"><img src="fig2_rho.png" alt="Client view versus uplink" width="520"></p>
<p align="center"><img src="fig4_la.png" alt="FedLite-LA trade-off" width="700"></p>

## What is here

| File | Purpose |
|---|---|
| `data.py` | loading and cleaning, label unification into six classes (edit `RULES`), 70/10/20 split, Dirichlet partition |
| `fl.py` | NumPy MLP; FedAvg, FedProx, FedAvg+sparsification/int8, FedPer, Ditto, local-only, **FedLite-P**, FedLite-PG; centralized MLP and decision tree |
| `run_experiments.py` | main comparison (5 seeds); writes a results JSON |
| `sweeps100.py` | alpha and rho sweeps at 100 rounds (5 seeds) |
| `exp_extra.py` | FedLite-PG (additional global head) and label-flipping poisoning experiments, 5 seeds |
| `merge_results.py` | merges the main run and the sweeps into one file |
| `make_outputs.py` | LaTeX tables, figures and `summary.txt` (facts only) |
| other files in this folder | raw results (`*.json`), tables (`*.tex`), figures (`*.png`) and `summary_main_100_rounds.txt` used in the paper |

`results_insdn_r100.json` holds the main results (T = 100 rounds); `sweeps100_raw.json` the sweeps (T = 100);
`pilot_30_rounds_results_insdn.json` an earlier pilot with T = 30 that is mentioned in the paper but not used for its tables.

## Data (not included)

The InSDN dataset (Elsayed, Le-Khac, Jurcut, IEEE Access 8, 2020) is public; download it from its official page.
Put `Normal_data.csv`, `OVS.csv` and `metasploitable-2.csv` in one folder. Raw data are not redistributed here.

## Reproduce the paper's results

```
pip install -r requirements.txt
python run_experiments.py --rounds 100 --no-sweeps --out results_insdn_r100.json \
  --data InSDN=DATA/Normal_data.csv,DATA/OVS.csv,DATA/metasploitable-2.csv
python sweeps100.py --data-dir DATA
python merge_results.py --main results_insdn_r100.json --sweeps sweeps100_raw.json --out results_merged.json
python make_outputs.py --results results_merged.json --outdir outputs
python exp_extra.py --data-dir DATA --out extra_results.json
```

Replace `DATA` with your folder. The main run takes about 10 minutes, the sweeps about 35 minutes and the extra experiments about 25 minutes on one CPU core.
Seeds 0 to 4 control the split, partition and initialization, so reruns should match the stored results up to small numerical differences between platforms.

Result keys in `extra_results.json`: `pg|alpha=...|seed` (FedLite-PG, with a lambda sweep under `lam_sweep`) and `poison2|method|frac=...|seed` (poisoning, honest clients only).
Keys starting with `poison|` come from a first run that also scored the malicious clients' own models; they are kept for transparency and are not used in the paper.

Quick check on synthetic data (the numbers are meaningless; never report them):

```
python run_experiments.py --synthetic --seeds 1 --rounds 3 --no-sweeps --out test.json
```

## Protocol summary

K = 20 clients, class-wise Dirichlet partition (alpha = 0.5 main), E = 1 local epoch, Adam (learning rate 1e-3, batch 128), MLP 64-32, FedProx mu = 0.01, Ditto lambda = 0.1,
top-k fraction rho = 0.1 with int8 quantization and error feedback. Split 70/10/20; the validation split picks the reported round.
Exact duplicates are removed before splitting; at most 20,000 flows per class are kept. Hyper-parameters were fixed, not tuned per method.

## Limits

Two public flow datasets rather than a live SDN testbed, an honest server assumed, payload bytes only, one simulated poisoning attack. See Section 7 of the paper.

## License

MIT (see `LICENSE`). Datasets keep their own licenses.

## Citation

Cite the paper (details to be added after publication).
