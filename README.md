# FemurSurfacePrediction
[![paper](https://img.shields.io/badge/PDF-Available-red?logo=adobeacrobatreader&logoColor=white)](https://papers.miccai.org/miccai-2024/paper/4076_paper.pdf)
[![Springer](https://img.shields.io/badge/Springer-LNCS%2015003-blue)](https://link.springer.com/chapter/10.1007/978-3-031-72384-1_35)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

This is the implementation of MICCAI 2024 paper "Prediction of Disease-Related Femur Shape Changes Using Geometric Encoding and Clinical Context on a Hip Disease CT Database."

<p align="center">
  <img src="src/img/fig1.jpg" alt="Workflow">
</p>

### Installation
1. Install PyTorch matching your CUDA version from [pytorch.org](https://pytorch.org/get-started/locally/).
2. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Build the CUDA extensions (`Chamfer3D` and `emd`):
   ```bash
   cd src/losses/Chamfer3D && python setup.py install && cd ../../..
   cd src/losses/emd && python setup.py install && cd ../../..
   ```

### Dataset
After correspondence construction using [GBCPD](https://github.com/ohirose/bcpd), create a tabular file with the following format as in `src/data/template_data.csv`.

#### Training
```
python position_inr.py --batch_size ${batch_size} --n_iteration ${num_iterations} --lr ${lr} \
--inr_model ${inr_model} --exp_name ${exp_name} --use_cosine_similarity --alpha 0. --beta 0. --data_root ${data_root} \
--domain_name ${domain_name} --info_root ${info_root} --gamma 1. --delta 1. --grading_diff --fold ${fold}
```
or run the shell script "run_train.sh" with your parameters.

#### Evaluation
```bash
python simple_position_evaluation.py \
  --pred_root /path/to/predictions \
  --gt_affected_root /path/to/data/affected \
  --gt_unaffected_root /path/to/data/unaffected
```

#### Citation
```
@InProceedings{Li_Prediction_MICCAI2024,
        author = { Li, Ganping and Otake, Yoshito and Soufi, Mazen and Masuda, Masachika and Uemura, Keisuke and Takao, Masaki and Sugano, Nobuhiko and Sato, Yoshinobu},
        title = { { Prediction of Disease-Related Femur Shape Changes Using Geometric Encoding and Clinical Context on a Hip Disease CT Database } },
        booktitle = {proceedings of Medical Image Computing and Computer Assisted Intervention -- MICCAI 2024},
        year = {2024},
        publisher = {Springer Nature Switzerland},
        volume = {LNCS 15003},
        month = {October},
        pages = {368--378}
}
```