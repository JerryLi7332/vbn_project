#!/bin/bash
# ============================================================
# run_spacetime_pool50.sbatch —— 辅助实验：合并脑区 × matched-N=50
#
# 用法：sbatch run_spacetime_pool50.sbatch
# 目的：三个合并脑区（VISp / THAL=LGd+LP / HPC=CA1+CA3+DG），
#   matched-N 从 20 提到 50（丘脑池单元数上限约束），
#   检验 N=20 下"压扁"的曲线在更高 SNR 下是否呈现时间结构
#   （峰值沿通路错开的"波"形态）。管线其余参数与主分析完全一致。
# 注意：丘脑池（LGd+LP）单元数有限，matched-N=50 仅 14 个 session
# 三池均达标（9F/5N），故本实验为 n=14 子集。
# 输出：spacetime_figures_n36_pool50/（独立目录，不覆盖主产物）
# 规模：14 session × 3 脑区 × 2 目标；
#   被杀后直接重新 sbatch（断点续跑）。
# ============================================================
#SBATCH --job-name=vbn_pool50
#SBATCH --partition=gpu5090        # 新集群分区（纯CPU任务不申请GPU）
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --output=/data2/lishuhua/vbn_output/logs/pool50_%j.out
#SBATCH --error=/data2/lishuhua/vbn_output/logs/pool50_%j.err

echo "=== job $SLURM_JOB_ID started at $(date) on $(hostname) ==="
cd /data3/users/lishuhua/vbn_project || exit 1

module load miniforge
source "$(conda info --base)/etc/profile.d/conda.sh" || exit 1
conda activate vbn || exit 1

export MPLBACKEND=Agg
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

export SPACETIME_SESSIONS="1044594870,1055240613,1063010385,1065449881,1067588044,1081079981,1081090969,1081431006,1108335514,1119946360,1120251466,1128520325,1130113579,1130349290"
export SPACETIME_REGIONS="VISp,THAL,HPC"
export SPACETIME_NMATCH=50
export SPACETIME_OUTDIR="spacetime_figures_n36_pool50"

python --version

echo "=== pool50 decoding started at $(date) ==="
python -u spacetime_decoding.py
status=$?
echo "=== pool50 decoding finished at $(date), exit code: $status ==="

ls -la /data2/lishuhua/vbn_output/spacetime_figures_n36_pool50/ 2>&1

exit $status
