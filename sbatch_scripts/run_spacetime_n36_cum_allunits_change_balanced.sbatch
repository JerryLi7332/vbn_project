#!/bin/bash
# all-units change 样本均衡：累计窗、不扣基线、六脑区。
#SBATCH --job-name=vbn_spt_cum_bal
#SBATCH --partition=gpu5090
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=48:00:00
#SBATCH --output=/data2/lishuhua/vbn_output/logs/spacetime_cum_bal_%j.out
#SBATCH --error=/data2/lishuhua/vbn_output/logs/spacetime_cum_bal_%j.err

set -euo pipefail
cd /data3/users/lishuhua/vbn_project
module load miniforge
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate vbn
export MPLBACKEND=Agg
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export SPACETIME_SESSIONS="1044385384,1044594870,1051155866,1055221968,1055240613,1055403683,1055415082,1062755779,1063010385,1065449881,1065908084,1067588044,1067781390,1071300149,1081079981,1081090969,1081429294,1081431006,1099598937,1104052767,1104297538,1108335514,1108528422,1109889304,1116941914,1117148442,1118324999,1118512505,1119946360,1120251466,1128520325,1128719842,1130113579,1130349290,1139846596,1140102579"
export SPACETIME_OUTDIR="/data2/lishuhua/vbn_output/spacetime_figures_n36_cum_allunits_change_balanced"
export SPACETIME_WINDOW_MODE="cumulative"
export SPACETIME_BASELINE_MODE="none"
export SPACETIME_NMATCH=100000
export SPACETIME_BALANCE_CHANGE=1
export SPACETIME_TARGETS="change"
export SPACETIME_REGIONS="LGd,LP,VISp,CA1,CA3,DG"
python -u spacetime_decoding.py
