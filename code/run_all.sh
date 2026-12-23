#!/bin/bash
# Full pipeline, in the order used for the paper. Run from the repository root after download_data.sh.
# Feature extraction is slow on a laptop (StarDist: about 3-6 tiles/s with 8 processes); the attention heads
# need a GPU for a reasonable run time. The hardware run (qbraid_hardware.py) costs money and is not included.
set -e
mkdir -p features results figures tok
# tile lists
find -H data/lc_colon -name "*.jpeg" | LC_ALL=C sort > features/lc_paths.txt
find data/CRC-VAL-HE-7K -name "*.tif" | LC_ALL=C sort > features/val_paths.txt
(cd code && python make_nct_subset.py)            # 1,500 tiles per class, seed 0
python code/msi_prepare.py data/MSI               # patient-level split; data/MSI holds MSIMUT_JPEG and MSS_JPEG
# nuclei, cell graphs, spectra, persistent homology (StarDist 2D_versatile_he)
python code/graph_features.py features/lc_paths.txt features/lc_graph --mpp 0.4 --scale 0.5 --procs 8
for s in val nct msi_train msi_test; do
  python code/graph_features.py features/${s}_paths.txt features/${s}_graph --mpp 0.5 --scale 2 --procs 8
  python code/cellphys.py features/${s}_graph_centroids.npz 112 features/${s}_cellphys.npz      # region graphs, packing descriptors
done
# color-only control
for s in lc val nct; do python code/colour_features.py features/${s}_paths.txt features/${s}_colour.npy; done
# frozen embeddings (class token) and the 17 tokens per tile for the attention heads
python code/deep_features.py features/lc_paths.txt vit_in21k features/lc_vit_in21k_tta.npy --tta
for m in vit_in21k phikon phikon2; do for s in lc val nct; do
  python code/deep_features.py features/${s}_paths.txt $m features/${s}_$m.npy; done; done
for m in phikon midnight; do for s in val nct msi_train msi_test; do
  python code/tokens.py features/${s}_paths.txt $m tok/tok_${s}_$m.npy; done; done
# LC25000 audit and split experiments
python code/lc_audit.py          # SIFT + RANSAC on embedding-kNN candidate pairs
python code/lc_null.py           # cross-class null distribution
python code/lc_regroup.py        # groups at the null-based threshold of 20 inliers
python code/lc_compare.py
python code/lc_experiment.py
python code/lc_finetune.py       # GPU
# descriptor fusion, learning curves, importance; variational quantum classifier
python code/nct_benchmark.py
python code/quantum_ablation.py
# attention heads with nuclear structure and their controls (GPU)
python code/topo_experiments.py tok main curves attn
DATA=msi python code/topo_experiments.py tok main curves attn
# quantum attention head and its classical twins (GPU)
python code/test_qsim.py
python code/test_qvit_batched.py
python code/qvit_experiments.py tok plateau sweep main curves shots
python code/qvit_repeat_runs.py tok
python code/qvit_circuit_ablation.py tok
# statistics and figures
python code/paper_statistics.py tok
python code/paper_figures.py fig1 fig2 fig3 fig4 fig5 fig6 fig7 figS1 figS2 figS3 figS4 figS5
