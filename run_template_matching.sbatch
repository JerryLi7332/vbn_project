#!/bin/bash
# ============================================================
# run_template_matching.sbatch —— 模板匹配（方案 A）全队列版 Slurm 提交脚本
#
# 用法：
#   sbatch run_template_matching.sbatch
# 日志：/data2/lishuhua/vbn_output/logs/template_matching_%j.{out,err}
# 规模：97 个 session（全基因型），每 session 100 次 null 平移
#   + 觉醒控制（安静50%窗口）+ matched-N 对照（20 单元 × 10 次抽样 × 100 nulls）
#   + 假模板阴性对照（随机方向模板，共享同批平移）。
#   单 session 约 1-2 分钟，全程预计 2-3.5 小时。
# ============================================================
#SBATCH --job-name=vbn_tm_content
#SBATCH --partition=gpu5090        # 新集群分区（纯CPU任务不申请GPU）
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4          # 计算以 numpy 向量操作为主，4 核足够
#SBATCH --mem=16G                  # 单 session 缓存（spikes/trials）进内存，余量充足
#SBATCH --time=04:00:00
#SBATCH --output=/data2/lishuhua/vbn_output/logs/template_matching_%j.out
#SBATCH --error=/data2/lishuhua/vbn_output/logs/template_matching_%j.err

echo "=== job $SLURM_JOB_ID started at $(date) on $(hostname) ==="
cd /data3/users/lishuhua/vbn_project || exit 1

# conda 在批处理模式下不读 .bashrc，必须显式 source
module load miniforge
source "$(conda info --base)/etc/profile.d/conda.sh" || exit 1
conda activate vbn || exit 1

export MPLBACKEND=Agg
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

python --version

echo "=== template matching full-cohort started at $(date) ==="
python template_matching.py
status=$?
echo "=== template matching full-cohort finished at $(date), exit code: $status ==="

# 产出清点
ls -la /data2/lishuhua/vbn_output/template_matching_figures/ 2>&1

exit $status
