#!/bin/bash
#SBATCH --job-name=vbn_tgm_quant_id
#SBATCH --partition=gpu5090
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --output=/data2/lishuhua/vbn_output/logs/tgm_quant_id_%j.out
#SBATCH --error=/data2/lishuhua/vbn_output/logs/tgm_quant_id_%j.err

set -euo pipefail
cd /data3/users/lishuhua/vbn_project
module load miniforge
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate vbn
export MPLBACKEND=Agg
export TGM_DIR="/data2/lishuhua/vbn_output/temporal_generalization_VISp_allunits"
export TGM_QUANT_OUTDIR="/data2/lishuhua/vbn_output/temporal_generalization_VISp_allunits/quantitative_analysis"
export TGM_TARGETS="identity"
python -u tgm_quantitative_analysis.py
