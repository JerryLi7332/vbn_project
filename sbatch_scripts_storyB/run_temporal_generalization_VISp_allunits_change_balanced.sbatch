#!/bin/bash
# V1 all-units 时间泛化：20ms 滑窗，不扣基线，identity/change 分开解码，change 训练集均衡。
#SBATCH --job-name=vbn_tg_visp_bal
#SBATCH --partition=gpu5090
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=48:00:00
#SBATCH --output=/data2/lishuhua/vbn_output/logs/tg_visp_bal_%j.out
#SBATCH --error=/data2/lishuhua/vbn_output/logs/tg_visp_bal_%j.err

set -euo pipefail
cd /data3/users/lishuhua/vbn_project
module load miniforge
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate vbn
export MPLBACKEND=Agg
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export TG_OUTDIR="/data2/lishuhua/vbn_output/temporal_generalization_VISp_allunits_change_balanced"
export TG_BALANCE_CHANGE=1

python -u temporal_generalization.py
