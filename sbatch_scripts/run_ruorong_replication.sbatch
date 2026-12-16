#!/bin/bash
# run_ruorong_replication.sbatch —— Ruorong 外推实验复现（类别平衡版）
# 用法：sbatch sbatch_scripts/run_ruorong_replication.sbatch
# 输出：/data2/lishuhua/vbn_output/ruorong_replication/
#SBATCH --job-name=vbn_ruorong_repl
#SBATCH --partition=gpu5090        # 新集群分区（纯CPU任务不申请GPU）
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --output=/data2/lishuhua/vbn_output/logs/ruorong_repl_%j.out
#SBATCH --error=/data2/lishuhua/vbn_output/logs/ruorong_repl_%j.err

set -euo pipefail

PYTHON=/data3/users/lishuhua/.conda/envs/vbn/bin/python
cd /data3/users/lishuhua/vbn_project || exit 1

$PYTHON --version
$PYTHON -u ruorong_replication.py

ls -la /data2/lishuhua/vbn_output/ruorong_replication/ 2>&1
