#!/bin/bash
project_dir="/path/to/your/project"
simg_path="/path/to/your/singularity_image.sif"
num_core=8
num_gpu=1
node="your_node_name"
batch_size=2
num_iterations=31000
lr=0.00004
domain_name="your_domain"
inr_model="nerf_feature_new"
fold="your_fold"
exp_name="your_experiment_name"
data_root="/path/to/your/data_root"
info_root="/path/to/your/info_root/fold_${fold}"

# Create slurm output directory
slurm_out="${project_dir}/slurm_out"
mkdir -p ${slurm_out}

# Submit the job using sbatch
sbatch --no-requeue --gres=gpu:${num_gpu} -n ${num_core} -D ${project_dir} -w ${node} -o "${slurm_out}/%j_${node}.out" \
--wrap="nvidia-smi && singularity exec --nv -B /path/to/nas ${simg_path} \
bash -c 'python position_inr.py --batch_size ${batch_size} --n_iteration ${num_iterations} --lr ${lr} \
--inr_model ${inr_model} --exp_name ${exp_name} --use_cosine_similarity --alpha 0. --beta 0. --data_root ${data_root} \
--domain_name ${domain_name} --info_root ${info_root} --gamma 1. --delta 1. --grading_diff --fold ${fold}'"
