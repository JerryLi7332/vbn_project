#!/bin/bash
# ============================================================
# run_spacetime.sbatch —— 故事线 A：时空解码地图（n=14 × 11 脑区全图）
#
# 用法：sbatch run_spacetime.sbatch
# 日志：/data2/lishuhua/vbn_output/logs/spacetime_%j.{out,err}
# 规模：14 session × 11 脑区 × 2 解码目标 × 24 窗口 × (1+20) null，
#   matched-N 10 次重复；单 session 约 1.5h，全程约 20h。
#   自带脑区级断点续跑：被杀后重新提交会跳过已完成的部分。
# ============================================================
#SBATCH --job-name=vbn_spacetime
#SBATCH --partition=gpu5090        # 新集群分区（纯CPU任务不申请GPU）
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --output=/data2/lishuhua/vbn_output/logs/spacetime_%j.out
#SBATCH --error=/data2/lishuhua/vbn_output/logs/spacetime_%j.err

echo "=== job $SLURM_JOB_ID started at $(date) on $(hostname) ==="
cd /data3/users/lishuhua/vbn_project || exit 1

module load miniforge
source "$(conda info --base)/etc/profile.d/conda.sh" || exit 1
conda activate vbn || exit 1

export MPLBACKEND=Agg
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

python --version

echo "=== spacetime decoding prototype started at $(date) ==="
python -u spacetime_decoding.py
status=$?
echo "=== spacetime decoding finished at $(date), exit code: $status ==="

ls -la /data2/lishuhua/vbn_output/spacetime_figures/ 2>&1

exit $status
