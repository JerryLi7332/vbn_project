#!/bin/bash
# ============================================================
# run_spacetime_logreg.sbatch —— 佐证任务：逻辑回归版时空解码
#
# 目的：检验主分析（LDA）得到的脑区时间秩序是否依赖分类器选择。
#   逻辑回归是 Qi 原分析（analysis.py）使用的解码器。
# 与主分析的差异（仅这三项，其余完全相同）：
#   解码器 logreg；matched-N 重复 10→5；null 20→10（佐证精度足够）。
# 输出目录独立（spacetime_figures_logreg/），不会覆盖主分析产物。
# 规模：3 脑区 × 14 session，预计 5-7 小时。
# ============================================================
#SBATCH --job-name=vbn_spacetime_lr
#SBATCH --partition=gpu5090        # 新集群分区（纯CPU任务不申请GPU）
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=/data2/lishuhua/vbn_output/logs/spacetime_logreg_%j.out
#SBATCH --error=/data2/lishuhua/vbn_output/logs/spacetime_logreg_%j.err

echo "=== job $SLURM_JOB_ID started at $(date) on $(hostname) ==="
cd /data3/users/lishuhua/vbn_project || exit 1

module load miniforge
source "$(conda info --base)/etc/profile.d/conda.sh" || exit 1
conda activate vbn || exit 1

export MPLBACKEND=Agg
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

export SPACETIME_DECODER=logreg
export SPACETIME_REPEATS=5
export SPACETIME_NULLS=10
export SPACETIME_OUTDIR=spacetime_figures_logreg
export SPACETIME_REGIONS=VISp,LGd,CA1

python --version

echo "=== spacetime decoding (logreg corroboration) started at $(date) ==="
python -u spacetime_decoding.py
status=$?
echo "=== finished at $(date), exit code: $status ==="

ls -la /data2/lishuhua/vbn_output/spacetime_figures_logreg/ 2>&1

exit $status
