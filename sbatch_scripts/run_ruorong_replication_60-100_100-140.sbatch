#!/bin/bash
# run_ruorong_replication_60-100_100-140.sbatch —— 时间链外推第 2 步
# 60-100ms → 外推 100-140ms，其余与 20-60→60-100 复现口径一致
# （类别平衡 change 集、VISp 全部神经元、舔水排除跟随晚窗终点 140ms）。
# 用法：sbatch sbatch_scripts/run_ruorong_replication_60-100_100-140.sbatch
#SBATCH --job-name=vbn_ruor_w2
#SBATCH --partition=gpu5090        # 新集群分区（纯CPU任务不申请GPU）
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=/data2/lishuhua/vbn_output/logs/ruorong_w2_%j.out
#SBATCH --error=/data2/lishuhua/vbn_output/logs/ruorong_w2_%j.err

set -euo pipefail

PYTHON=/data3/users/lishuhua/.conda/envs/vbn/bin/python
cd /data3/users/lishuhua/vbn_project || exit 1

export RUORONG_EARLY_MS="60,100"
export RUORONG_LATE_MS="100,140"

$PYTHON --version
$PYTHON -u ruorong_replication.py

ls -la /data2/lishuhua/vbn_output/ruorong_replication/60-100_to_100-140/ 2>&1
