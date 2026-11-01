#!/bin/bash
# ============================================================
# run_late_window.sbatch —— 故事线 B 第一步：晚期窗贡献者分析（队列版）
#
# 用法：sbatch run_late_window.sbatch
# 日志：/data/lishuhua/vbn_output/logs/late_window_%j.{out,err}
# 规模：n=14 老队列（7 Fam + 7 Nov），单 session 约 15s，全程约 5 分钟。
# ============================================================
#SBATCH --job-name=vbn_latewin
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/data/lishuhua/vbn_output/logs/late_window_%j.out
#SBATCH --error=/data/lishuhua/vbn_output/logs/late_window_%j.err

echo "=== job $SLURM_JOB_ID started at $(date) on $(hostname) ==="
cd /home/lishuhua/vbn_project || exit 1

source "$HOME/miniconda3/etc/profile.d/conda.sh" || exit 1
conda activate vbn || exit 1

export MPLBACKEND=Agg
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

python --version

echo "=== late-window contributors cohort started at $(date) ==="
python late_window_contributors.py
status=$?
echo "=== late-window contributors finished at $(date), exit code: $status ==="

ls -la /data/lishuhua/vbn_output/late_window_figures/ 2>&1

exit $status
