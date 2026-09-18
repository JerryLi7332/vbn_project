#!/bin/bash
# ============================================================
# run_extraction.sbatch —— VBN 提取流水线 Slurm 提交脚本
#
# 用法：
#   mkdir -p /data/lishuhua/vbn_output/logs   # 首次提交前必须执行
#   sbatch run_extraction.sbatch
#
# 当前配置：单 session 调试模式（manual_session_ids=[1044385384]，
# 在 vbn_extraction.py PART 0 里改）。14 个 session 全量时也用
# 同一个脚本，不用动这里。
# ============================================================
#SBATCH --job-name=vbn_extract
#SBATCH --partition=debug          # 本机唯一分区（单节点"集群"）
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8          # NWB 解析基本单线程，8 核足够且不多占
#SBATCH --mem=48G                  # 整 session 的 spike/stim 表要进内存
#SBATCH --time=06:00:00            # 单 session 预计 <30min，留足余量
#SBATCH --output=/data/lishuhua/vbn_output/logs/vbn_extract_%j.out
#SBATCH --error=/data/lishuhua/vbn_output/logs/vbn_extract_%j.err

# 打印环境信息进日志，方便事后排查（谁在跑、什么版本）
echo "=== job $SLURM_JOB_ID started at $(date) on $(hostname) ==="
cd /home/lishuhua/vbn_project || exit 1

# conda 在批处理模式下不读 .bashrc，必须显式 source
source "$HOME/miniconda3/etc/profile.d/conda.sh" || exit 1
conda activate vbn || exit 1

# 防线程爆炸：numpy 的 BLAS 线程数默认=nproc，在共享节点上会超卖
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

python --version
pip list 2>/dev/null | grep -iE "^(allensdk|numpy|pandas|pynwb|hdmf|h5py|scipy) "

echo "=== extraction started at $(date) ==="
python vbn_extraction.py
status=$?
echo "=== extraction finished at $(date), exit code: $status ==="

# 产出清点：列出生成的文件，一眼判断完整性
ls -la /data/lishuhua/vbn_output/ 2>&1
ls -la /data/lishuhua/vbn_output/session_cache/ 2>&1

exit $status
