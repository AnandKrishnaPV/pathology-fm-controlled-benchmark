# Nuclear topology and quantum attention on pathology foundation models: a controlled benchmark

Code, nuclear descriptors, and results of a benchmark in colorectal histology. It asks what explicit nuclear structure and quantum circuits add to frozen pathology foundation models when each addition is compared with a control that removes only that addition.

| Added component | Control |
|---|---|
| 72 handcrafted nuclear descriptors, fused with the embedding | the embedding alone |
| Attention bias from the cell graph of a tile | the cell graph of another tile; a patch grid without nuclei |
| Quantum attention head (QViT) | two classical twins with small dense layers in place of the circuits |

**Foundation models** (all frozen): Phikon, Phikon-v2, and Midnight-12k.

**Tasks:** nine-class tissue typing, trained on 13,500 tiles of NCT-CRC-HE-100K and tested on the 7,180 tiles of CRC-VAL-HE-7K; and prediction of microsatellite instability (MSI) from TCGA tumor tiles, with 252 training and 108 test patients.

## Main results

Mean paired differences over five seeds, with 95% confidence intervals:

| Component minus control | Phikon | Midnight |
|---|---|---|
| Cell graph of the tile − graph of another tile, tissue typing (balanced accuracy) | −0.0002 (−0.0017 to 0.0012) | −0.0003 (−0.0012 to 0.0006) |
| Cell graph of the tile − graph of another tile, MSI (patient-level AUC) | 0.003 (−0.016 to 0.022) | −0.006 (−0.021 to 0.008) |
| QViT − parameter-matched twin, tissue typing (balanced accuracy) | 0.0001 (−0.0058 to 0.0061) | 0.0010 (−0.0002 to 0.0021) |

Heads on frozen tokens, tissue typing (external balanced accuracy, mean ± SD over five seeds):

| Head | Phikon | Midnight |
|---|---|---|
| QViT (quantum circuits, simulated exactly) | 0.938 ± 0.003 | 0.960 ± 0.001 |
| Classical twin, parameter-matched | 0.937 ± 0.004 | 0.959 ± 0.002 |
| Classical twin, same shape | 0.938 ± 0.004 | 0.958 ± 0.002 |
| Conventional transformer head | 0.935 ± 0.003 | 0.959 ± 0.001 |
| Linear probe | 0.947 | 0.962 |

- **Descriptor fusion** changed the external balanced accuracy of the embeddings by −0.2 to +0.3 percentage points.
- **The trained QViT did not rely on its circuits.** In 20 further runs per foundation model, setting the outputs of all four circuits to zero changed its balanced accuracy by +0.23 points on Phikon (95% CI 0.03 to 0.43) and −0.01 points on Midnight (−0.08 to 0.06). The parameter-matched twin lost 3.7 and 1.4 points.
- **One training run can mislead.** A single run suggested a quantum advantage (McNemar *p* = 4 × 10⁻¹⁴) that disappeared over five seeds.
- **Hardware.** On the Rigetti Cepheus-1 processor, the circuit outputs for one test tile were uncorrelated with exact simulation (*r* = 0.005, 408 values, no error mitigation).
- **Leakage in LC25000.** The 10,000 colon images fall into 494 recovered source groups. Under random splits, 99.8% of the test images have an image from the same source group in the training fold.

The training settings of the heads were not optimized, so the absolute values may improve with better training.

## Layout

```
code/       all scripts; run_all.sh gives the order
features/   nuclear descriptors, nucleus centroids, cell-graph Laplacians, color features, tile lists
results/    result tables, predictions, LC25000 source groups, hardware counts, one trained QViT
```

Foundation-model embeddings and patch tokens are too large to store here. `deep_features.py` and `tokens.py` regenerate them.

| Scripts | Purpose |
|---|---|
| `graph_features.py`, `cellphys.py`, `colour_features.py` | nucleus segmentation, nuclear descriptors, region graphs and packing descriptors, color-only features |
| `deep_features.py`, `tokens.py` | embeddings and patch tokens of the foundation models |
| `lc_*.py` | leakage audit of LC25000 |
| `nct_benchmark.py`, `quantum_ablation.py` | descriptor fusion, learning curves, variational quantum classifier |
| `topoformer.py`, `topo_experiments.py`, `msi_prepare.py` | attention heads with nuclear structure and their controls, MSI split |
| `qsim.py`, `qvit.py`, `qvit_experiments.py` | circuit simulator, quantum attention head, classical twins, and their experiments |
| `qvit_batched.py`, `qvit_repeat_runs.py`, `qvit_circuit_ablation.py` | 20 further runs and the test with the circuits switched off |
| `qbraid_hardware.py` | circuits of the trained head on quantum hardware |
| `paper_statistics.py`, `paper_figures.py` | derived statistics and all figures |
| `test_qsim.py`, `test_qvit_batched.py` | tests of the simulators |

## Quick start: statistics and figures from the stored results

No images, GPU, or foundation models are needed.

```bash
python -m venv .venv && source .venv/bin/activate
pip install numpy pandas scipy scikit-learn matplotlib pillow ripser
python code/paper_statistics.py                                   # about 10 s
python code/paper_figures.py fig3 fig4 fig5 fig6 fig7 figS2 figS3 figS4 figS5
```

Fig. 1, Fig. 2, and Fig. S1 also show image tiles and need the downloaded data.

## Full pipeline

```bash
pip install -r requirements.txt
bash code/download_data.sh        # NCT-CRC-HE-100K, CRC-VAL-HE-7K, LC25000 (needs the Kaggle CLI)
bash code/run_all.sh
```

All scripts run from the repository root. Nucleus segmentation is the slowest step (about three to six tiles per second with several processes on a laptop). The attention heads were trained on Kaggle notebooks with NVIDIA T4 GPUs.

`qbraid_hardware.py` is not part of `run_all.sh`, because it uses paid hardware. It reads the API key saved by the qBraid SDK and submits nothing unless the estimated cost is known and within the limit given with `--budget`.

## Which file belongs to which table or figure

| Item | Files in `results/` |
|---|---|
| Table 2 | `seed_paired_differences.csv` |
| Table 3 | `qvit_main.csv`, `qvit_main_ci.json` |
| Fig. 4 | `external_test_exact.csv`, `fusion_differences.csv` |
| Fig. 5 | `topo_crc_main.csv`, `topo_msi_main.csv`, `topo_msi_curves.csv`, `seed_paired_differences.csv` |
| Fig. 6 | `qvit_main.csv`, `qvit_curves.csv`, `qvit_shots.csv` |
| Fig. 7 | `qvit_sweep.csv`, `qvit_plateau.csv` |
| Hardware run | `qbraid_aws_rigetti_qpu_cepheus-1-108q_*` |
| Table S3 | `lc_threshold_sensitivity.csv` |
| Table S4, Fig. S1 | `lc_split_results.csv`, `lc_audit_pairs.csv`, `lc_groups.csv`, `lc_finetune.csv` |
| Table S5 | `lc_finetune.csv` |
| Table S6 | names of the descriptors in `features/nct_graph.json` |
| Table S7, Fig. S2 | `nct_main.csv`, `external_test_exact.csv`, `nct_extras.json` |
| Table S8, Fig. S5 | `quantum_ablation.csv` |
| Fig. S3 | `nct_learning_curve.csv` |
| Fig. S4 | `nct_perm_importance.csv` |
| Table S9 | `topo_crc_main.csv`, `topo_crc_v1_main.csv`, `topo_msi_main.csv` |
| Table S10 | `topo_crc_v1_curves.csv`, `topo_msi_curves.csv` |
| Table S11 | `qvit_repeat_runs.csv`, `qvit_repeat_preds.npz` |
| Other statistics in the text | `paper_statistics.json`, `variants_minus_plain.csv`, `*_mcnemar.csv`, `qvit_circuit_ablation.csv` |

Tables S1 and S2 summarize the literature.

## Notes for reruns

- In `qvit_experiments.py`, the seed fixes the order of the training tiles, but the initial weights are drawn before it is set. A rerun therefore gives slightly different values. In `qvit_repeat_runs.py`, the seed fixes both.
- Files named `topo_crc_v1_*` belong to a first run of the tissue-typing experiment, in which the diffusion times shared the learning rate of all other parameters (10⁻³). The code contains the final setting (5 × 10⁻²). The tissue-typing runs with few labels were done only in the first run.
- The last R<sub>Z</sub> rotation on each qubit cannot influence the output, so 96 of the 128 circuit angles in the head are effective. The parameter-matched twin has 96 parameters in its four maps.

## Data

- **NCT-CRC-HE-100K and CRC-VAL-HE-7K:** Kather et al., PLoS Medicine 16:e1002730 (2019); [Zenodo record 1214456](https://zenodo.org/records/1214456).
- **MSI tiles:** Kather et al., Nature Medicine 25:1054–1056 (2019); [Zenodo record 2530835](https://zenodo.org/records/2530835). We used the JPEG copy on Kaggle (`joangibert/tcga_coad_msi_mss_jpg`). Place its folders `MSIMUT_JPEG` and `MSS_JPEG` in `data/MSI/`.
- **LC25000:** Borkowski et al., arXiv:1912.12142 (2019).
- **LC25000-clean:** Batchkala et al. (2024), https://github.com/GeorgeBatch/LC25000-clean.

Foundation models on Hugging Face: `owkin/phikon`, `owkin/phikon-v2`, `kaiko-ai/midnight`.

## License

Code: MIT. Derived features and results: CC BY 4.0. The datasets and foundation models keep their own licenses.
