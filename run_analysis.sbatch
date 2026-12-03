#!/bin/bash
# ============================================================
# run_analysis.sbatch —— analysis.py（n=14 复现分析）Slurm 提交脚本
#
# 用法：
#   sbatch run_analysis.sbatch
# 日志：/data2/lishuhua/vbn_output/logs/vbn_analysis_%j.{out,err}
# 预计 1-2 小时（TEST 1 的 14 session × 50 permutation 是主要耗时）。
# 中断后重提同一脚本：PART 1 的 csv/图有跳过逻辑，TEST 1/2 无缓存会重算。
# ============================================================
#SBATCH --job-name=vbn_analysis
#SBATCH --partition=gpu5090        # 新集群分区（纯CPU任务不申请GPU）
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G                  # TEST 4 逐个解析 2-4GB NWB 并建 tensor
#SBATCH --time=12:00:00            # 指导估计 1-2h，留足余量

# 输出/错误日志目录必须已存在（%j 在提交时替换）
#SBATCH --output=/data2/lishuhua/vbn_output/logs/vbn_analysis_%j.out
#SBATCH --error=/data2/lishuhua/vbn_output/logs/vbn_analysis_%j.err

echo "=== job $SLURM_JOB_ID started at $(date) on $(hostname) ==="
cd /data3/users/lishuhua/vbn_project || exit 1

# conda 在批处理模式下不读 .bashrc，必须显式 source
module load miniforge
source "$(conda info --base)/etc/profile.d/conda.sh" || exit 1
conda activate vbn || exit 1

# 无显示环境：matplotlib 用 Agg 后端，防 plt 报错
export MPLBACKEND=Agg
# 防线程爆炸：BLAS 线程数对齐申请核数
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

python --version
pip list 2>/dev/null | grep -iE "^(allensdk|numpy|pandas|pynwb|hdmf|scikit-learn|joblib|matplotlib) "

echo "=== analysis started at $(date) ==="
python analysis.py
status=$?
echo "=== analysis finished at $(date), exit code: $status ==="

# 产物清点：根目录 csv + 三个图目录 + TEST 4 缓存
echo "--- OUTPUT_DIR csv ---"
ls /data2/lishuhua/vbn_output/*.csv 2>&1
echo "--- figures ---"
ls /data2/lishuhua/vbn_output/figures/ 2>&1 | head -20
echo "--- orthogonal_subspace_figures ---"
ls /data2/lishuhua/vbn_output/orthogonal_subspace_figures/ 2>&1 | head -10
echo "--- trajectory_and_heatmap_figures ---"
ls /data2/lishuhua/vbn_output/trajectory_and_heatmap_figures/ 2>&1
echo "--- nwb_read_cache 大小 ---"
du -sh /data2/lishuhua/vbn_output/nwb_read_cache 2>&1

exit $status
