#!/bin/bash
# run_ruorong_replication_40-80_80-120.sbatch —— 时间链外推（错位步）
# 40-80ms → 外推 80-120ms，其余与 20-60→60-100 复现口径一致
# （类别平衡 change 集、VISp 全部神经元、舔水排除跟随晚窗终点 120ms）。
# 用法：sbatch sbatch_scripts/run_ruorong_replication_40-80_80-120.sbatch
#SBATCH --job-name=vbn_ruor_w15
#SBATCH --partition=gpu5090        # 新集群分区（纯CPU任务不申请GPU）
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=/data2/lishuhua/vbn_output/logs/ruorong_w15_%j.out
#SBATCH --error=/data2/lishuhua/vbn_output/logs/ruorong_w15_%j.err

set -euo pipefail

PYTHON=/data3/users/lishuhua/.conda/envs/vbn/bin/python
cd /data3/users/lishuhua/vbn_project || exit 1

export RUORONG_EARLY_MS="40,80"
export RUORONG_LATE_MS="80,120"

$PYTHON --version
$PYTHON -u ruorong_replication.py

ls -la /data2/lishuhua/vbn_output/ruorong_replication/40-80_to_80-120/ 2>&1
