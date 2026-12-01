# Verifying a Neural Antibiotic Dosing Controller

Code and artifacts for the F21ZK coursework report *Verifying a Neural Antibiotic
Dosing Controller: A Case Study with Vehicle and CORA*.

A small ReLU network maps a patient state to an oral antibiotic dose. We check it at
three levels:

```
training (PGD + adversarial training)  →  network level: Vehicle + Marabou (+ PDT)  →  system level: CORA reachability
training/train_verify_pdt.ipynb           verification/dose_properties.vcl             cora/run_experiments.m, run_nn_experiments.m
```

- **Network input:** always `[C, T, WBC, Age, Weight]`. Units are µg/mL, °C, simulator units, years and kg.
- **Network output:** the dose in mg.
- **Input standardisation:** the network expects standardised inputs. The statistics are in `verification/scalers_300.json`. The Vehicle spec and the CORA loader apply this standardisation; the ONNX graph does not.

## Layout

```
training/
  train_verify_pdt.ipynb      data split, base + adversarial training, PGD, ONNX export, PDT, report numbers
  data_robust_300/            300 simulated patients × 47 steps (states + reference doses)
  heatmap_*.png               mean dose over pairs of inputs (heatmap_C_T.png = Fig. 2)
verification/
  dose_properties.vcl         P1 (dose ≥ 0) and P2 (recovered ⇒ dose ≤ 20 mg) — Appendix A
  dose_properties_training.vcl  P2 as compiled into the PDT loss
  prepare_assets.py           ONNX export helper, IDX dataset / scaler writer
  scalers_300.json            standardisation statistics of the training split
  data/*.idx                  dataset split in IDX format
  models/                     the four exported networks (see below)
  results/                    Vehicle log + summary, PDT history, empirical numbers (results_v2.json)
cora/
  setup_cora.m                puts CORA on the MATLAB path (CORA_DIR)
  run_experiments.m           open loop: any dose in U = [0, Dmax] every 2 h — Table 3, Fig. 3
  run_nn_experiments.m        closed loop with the network — Table 4, Figs. 4–5
  networks/                   ONNX → .mat conversion, onnxruntime reference outputs
  results/, results_nn/       figures, summary.csv, run log
```

## Networks

| Report name | ONNX file (`verification/models/`) | CORA id | Notes |
|---|---|---|---|
| Base | `base_300_v2_linear.onnx` | – | no output ReLU; fails P1 |
| Base+ReLU | `base_300_v2.onnx` | `base300v2` | `relu(z·σ_y + μ_y)`; proves P1; used in Sect. 5.3 |
| PDT | `pdt_property2_v2.onnx` | `pdt300v2` | Base+ReLU fine-tuned with the Vehicle P2 loss |
| Adversarial | `robust_300_v2.onnx` | – | PGD adversarial training (Sect. 3.3) only |

## Where each result comes from

| Report | Produced by | Stored in |
|---|---|---|
| Sect. 3.3 MAE, PGD numbers | notebook | `verification/results/results_v2.json` |
| Fig. 2 | notebook | `training/heatmap_C_T.png` |
| Table 2 (Vehicle) | `vehicle verify` (below) | `verification/results/vehicle_log.txt`, `vehicle_summary.json` |
| Sect. 4.2 PDT, sampled P2 rates | notebook | `verification/results/pdt_property2_v2_history.csv`, `results_v2.json` |
| Table 3, Fig. 3 | `cora/run_experiments.m` | `cora/results/` |
| Table 4, Figs. 4–5 | `cora/run_nn_experiments.m` | `cora/results_nn/base300v2_*`, `summary.csv`, `run_log.txt` |

The closed-loop results for `pdt300v2` are also included. The report does not discuss them.

## Setup

- **Python 3.11:** `pip install -r requirements.txt`. This also installs the `vehicle` CLI and Marabou.
- **MATLAB with [CORA](https://github.com/TUMcps/CORA):** add CORA to the path, or `export CORA_DIR=/path/to/CORA` before starting MATLAB. The Deep Learning Toolbox is not needed, because the networks are loaded from `.mat` weight files.

## Reproduce

All commands run from the repository root.

1. **Train, attack, export and run PDT.** Run `training/train_verify_pdt.ipynb` top to bottom. It overwrites `verification/models/*.onnx`, `verification/results/*` and the heatmaps. Training is seeded, but TensorFlow results can still differ slightly between machines.

2. **Network-level verification (Table 2).** Each query takes under 1 s.
   ```bash
   for NET in base_300_v2_linear base_300_v2 pdt_property2_v2; do
     for P in property1DoseBounds property2RecoveredLowDose; do
       vehicle verify --specification verification/dose_properties.vcl \
         --network regressor:verification/models/$NET.onnx --property $P --solver Marabou
     done
   done
   ```
   Expected results:
   - Base: P1 fails and P2 fails.
   - Base+ReLU: P1 is proved and P2 fails (27.5 mg).
   - PDT: P1 is proved and P2 fails (33.5 mg).

3. **Convert the networks for CORA.** This step is only needed after retraining.
   ```bash
   uv run --no-project --with onnx --with onnxruntime --with numpy --with scipy \
       python -I cora/networks/onnx_to_mat.py
   uv run --no-project --with onnxruntime --with numpy --with pandas \
       python -I cora/networks/check_networks.py
   ```
   `run_nn_experiments.m` checks that the CORA network matches `reference_outputs.csv`.

4. **System-level reachability.** Run in MATLAB from `cora/`:
   ```matlab
   run_experiments                          % open loop, ~4 min
   run_nn_experiments({'base300v2'})        % closed loop, ~15 min (naive_population: 81 boxes)
   run_nn_experiments                       % base300v2 and pdt300v2
   ```

## Model

The patient model is an oral one-compartment (Bateman) PK model with a linear PD effect on temperature and WBC:

- PK: `dA/dt = −Ka·A`, `dC/dt = Ka·A/Vd − Ke·C`
- Doses: every `td = 2 h`, the dose is added to the gut amount, `A ← A + D`.
- Parameters: `Ka = 4.5`, `Ke = 3.5`, `Vd = 10`.
- Unsafe set: overdose, `C ≥ 30 µg/mL`.

All parameters are listed in the headers of the two `.m` files. The dataset and the reference dosing policy come from the
[drug-verification](https://github.com/lstrsrmn/drug-verification) simulator.
