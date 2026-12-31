<div align="center">

# FemurSurfacePrediction

*Official PyTorch implementation of **MICCAI 2024**: "Prediction of Disease-Related Femur Shape Changes Using Geometric Encoding and Clinical Context on a Hip Disease CT Database"*

[![MICCAI 2024 PDF](https://img.shields.io/badge/MICCAI%202024-PDF-b31b1b?logo=adobeacrobatreader&logoColor=white)](https://papers.miccai.org/miccai-2024/paper/4076_paper.pdf)
[![Springer LNCS 15003](https://img.shields.io/badge/Springer-LNCS%2015003-0077b6)](https://link.springer.com/chapter/10.1007/978-3-031-72384-1_35)
[![PyTorch](https://img.shields.io/badge/PyTorch-%E2%89%A51.13-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

[Overview](#overview) &middot;
[Repository Structure](#repository-structure) &middot;
[Installation](#installation) &middot;
[Dataset](#dataset) &middot;
[Training](#training) &middot;
[Evaluation](#evaluation) &middot;
[Citation](#citation)

</div>

---

## Overview

This repository provides the training and evaluation pipeline for predicting disease-related 3D femur surface deformation from hip disease CT data. The method combines an **implicit neural representation (INR)** conditioned on sinusoidal **3D geometric positional encoding** and **patient clinical context** (demographics, side, and disease grading differences) to reconstruct affected femoral shapes from unaffected references.

<p align="center">
  <img src="src/img/fig1.jpg" alt="FemurSurfacePrediction workflow" width="90%">
  <br>
  <em>Overview of the proposed geometric encoding and clinical context framework for femur shape prediction.</em>
</p>

## Repository Structure

```text
FemurSurfacePrediction/
├── position_inr.py                 # Main training and test-time inference script
├── simple_position_evaluation.py   # Geometric surface evaluation (cKDTree + VTK)
├── run_train.sh                    # Example Slurm + Singularity cluster job script
├── requirements.txt                # Python dependencies
└── src/
    ├── data/                       # Template CSV metadata format
    ├── dataset/                    # Paired point cloud datasets and collate helpers
    ├── layers/                     # Reusable MLP/conv building blocks
    ├── losses/                     # Chamfer, cosine, Huber, and CUDA extensions (Chamfer3D, emd)
    ├── models/                     # INR decoders and vectorized CoordsEncoder
    └── utils/                      # VTK I/O, normalization, seeding, and CT helpers
```

## Installation

1. Install PyTorch matching your CUDA version from [pytorch.org](https://pytorch.org/get-started/locally/).
2. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Compile the CUDA extensions (`Chamfer3D` and `emd`):
   ```bash
   cd src/losses/Chamfer3D && python setup.py install && cd ../../..
   cd src/losses/emd && python setup.py install && cd ../../..
   ```

## Dataset

After establishing point-to-point surface correspondence with [GBCPD](https://github.com/ohirose/bcpd), prepare a metadata spreadsheet following `src/data/template_data.csv` and organize the directories as follows:

```text
${data_root}/
├── affected/<case_id>/femur_rreg.vtk
└── unaffected/<case_id>/femur_rreg.vtk

${info_root}/
├── ${domain_name}_${fold}_train.txt
├── ${domain_name}_${fold}_test.txt
└── ${domain_name}_${fold}.xlsx
```

## Training

Run `position_inr.py` directly on a local GPU:

```bash
python position_inr.py \
  --batch_size 2 \
  --n_iteration 31000 \
  --lr 4e-5 \
  --inr_model nerf_feature_new \
  --exp_name femur_exp \
  --data_root /path/to/data_root \
  --domain_name femur \
  --info_root /path/to/info_root \
  --fold fold0 \
  --use_cosine_similarity \
  --alpha 0.0 --beta 0.0 --gamma 1.0 --delta 1.0 \
  --grading_diff \
  --num_workers 4
```

Alternatively, adapt `run_train.sh` for Slurm + Singularity clusters.

| Argument | Description |
| :--- | :--- |
| `--inr_model` | Decoder architecture key from `NerfModels` (e.g., `position_mlp`, `nerf_feature_new`, `vanilla_mlp`) |
| `--n_vertex` | Number of surface vertices per shape (default: `8192`) |
| `--grading_diff` | Condition on disease grading difference (`kl_diff`, `crowe_diff`) |
| `--use_cosine_similarity` | Include cosine similarity loss term (weighted by `--alpha`) |
| `--num_workers` | DataLoader worker processes (default: `4`) |
| `--amp` | Optional CUDA automatic mixed precision (off by default for FP32 reproducibility) |

## Evaluation

Evaluate predicted meshes against affected ground-truth surfaces and unaffected baselines:

```bash
python simple_position_evaluation.py \
  --pred_root /path/to/predictions \
  --gt_affected_root /path/to/data_root/affected \
  --gt_unaffected_root /path/to/data_root/unaffected \
  --save_dir /path/to/evaluation_output
```

Add `--compute_emd` to also compute Earth Mover's Distance (slower). Results are exported as Excel sheets under `<save_dir>/cut_pc/` with the following metrics: `p2f` (point-to-face), `chamfer_l1`, `chamfer_l2`, `hd` (Hausdorff), `hd95`, `fscore`, and optional `emd`.

## Citation

If you find this repository helpful in your research, please cite our MICCAI 2024 paper:

```bibtex
@InProceedings{Li_Prediction_MICCAI2024,
  author    = {Li, Ganping and Otake, Yoshito and Soufi, Mazen and Masuda, Masachika and Uemura, Keisuke and Takao, Masaki and Sugano, Nobuhiko and Sato, Yoshinobu},
  title     = {Prediction of Disease-Related Femur Shape Changes Using Geometric Encoding and Clinical Context on a Hip Disease CT Database},
  booktitle = {Proceedings of Medical Image Computing and Computer Assisted Intervention -- MICCAI 2024},
  year      = {2024},
  publisher = {Springer Nature Switzerland},
  volume    = {LNCS 15003},
  month     = {October},
  pages     = {368--378}
}
```

## License

This project is released under the [MIT License](LICENSE).
