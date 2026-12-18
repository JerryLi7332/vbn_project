#!/bin/bash
# run_ruorong_replication_100-140_140-180.sbatch —— 时间链外推第 3 步
# 100-140ms → 外推 140-180ms，其余与 20-60→60-100 复现口径一致
# （类别平衡 change 集、VISp 全部神经元、舔水排除跟随晚窗终点 180ms）。
# 用法：sbatch sbatch_scripts/run_ruorong_replication_100-140_140-180.sbatch
#SBATCH --job-name=vbn_ruor_w3
#SBATCH --partition=gpu5090        # 新集群分区（纯CPU任务不申请GPU）
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=/data2/lishuhua/vbn_output/logs/ruorong_w3_%j.out
#SBATCH --error=/data2/lishuhua/vbn_output/logs/ruorong_w3_%j.err

set -euo pipefail

PYTHON=/data3/users/lishuhua/.conda/envs/vbn/bin/python
cd /data3/users/lishuhua/vbn_project || exit 1

export RUORONG_EARLY_MS="100,140"
export RUORONG_LATE_MS="140,180"

$PYTHON --version
$PYTHON -u ruorong_replication.py

ls -la /data2/lishuhua/vbn_output/ruorong_replication/100-140_to_140-180/ 2>&1
