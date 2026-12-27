# BW-TEP-PRISM

**Strictly Causal Canonical Variate State-Space, Multi-Scale EWMA/CUSUM Innovation Accumulators, Dilated Causal-TCN-SE, and Conformal Safety Interlocks on the Official Tennessee Eastman Process**

- **Author:** Theo Coleman (BespokeWorks AI Ltd, [https://bespokeworks.ai](https://bespokeworks.ai))
- **Preprint (CC-BY-4.0):** [BW_TEP_PRISM_PREPRINT.pdf](BW_TEP_PRISM_PREPRINT.pdf) (Paper #149)
- **Benchmark:** Official MIT Braatz Lab Tennessee Eastman Process (42 SHA-256 pinned `.dat` files, 52 coupled process sensors, Normal `d00` + all 20 industrial faults `IDV(1)..IDV(20)`)

## Headline Verified Results (`0.000e+00` Offline Replay Drift & `0.000000e+00` Future Causality Drift)

- **Task A (Fault Detection across ALL 20 Faults & 17 Detectable Faults, 4,160 Locked Normal FAR Evals):**
  - **BW-TEP-PRISM (100% Normal-Only Unsupervised Interlock, ZERO Fault Labels):** **`#1/10` Detectable-17 FDR = `94.46%`**, **`#1/10` All-20 AUROC = `0.9281`**, **`All-20 FDR = 81.23%`**, **`Det-17 ADD = 19.94` samples** at certified held-out **`FAR = 0.91% <= 1.0%`** (beating Larimore `CVA-T2/Q 79.54%` `p=7.65e-03`, `DPCA 75.29%` `p=9.54e-04`, `Ablation No-CausalEWMA 75.85%` `p=3.35e-03`, and cutting FAR `5.0x` vs failing `Ablation No-CVA 4.52%`).
- **Task B (21-Class Post-Fault Diagnosis across 16,960 Locked Evals & Mondrian-LAC Triage):**
  - **BW-TEP-PRISM (Fold-Clean 5-Family Causal Stack incl. `ChannelLayerNorm1d` `CausalTCNSE`):** **`#1/6` All-21 Accuracy = `75.83%`**, **`#1/6` All-21 Macro-F1 = `75.87%`** (`Det-18 Acc = 81.63%`, `Det-18 F1 = 83.46%`, winning `16W-2T-2L p=7.38e-03` over `Ablation No-CVA`), with sharpest **Mondrian-LAC 90%/95% triage** (`92.07%` at `|C| = 2.15` and `94.90%` at `|C| = 2.97`, `2.3x-2.5x` smaller than static GBDTs).

## Reproducibility

Place the official 42 MIT Braatz Lab `.dat` files in `raw_tep/` (SHA-256 verified against `data/manifest_tep_sha256.json`), then run:

```bash
python tep_data.py
python run_tep_prism.py
python generate_tep_report_and_plots.py
pytest -v test_tep_op16.py
```

![BW-TEP-PRISM Dashboard](results/bw_tep_prism_dashboard.png)
