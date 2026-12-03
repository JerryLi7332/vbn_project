#!/bin/bash
# ============================================================
# run_ratematch.sbatch —— LP 率混淆排查第 2 步：率匹配重跑
#
# 用途：sbatch run_ratematch.sbatch
# 内容：LP/LGd/VISp 三脑区 × 14 session，仅 change 解码；
#   抽样改为率匹配（以同 session VISp 率分布为基准），
#   检验"LP change 起跳最早"是否发放率假象。
# 输出：/data2/lishuhua/vbn_output/spacetime_figures_ratematch/
#   （独立目录，不覆盖主产物）；自带 session 级断点续跑。
# 规模：约为 job524 的 1/7（3 脑区 × 1 目标），预计 2~4h。
# ============================================================
#SBATCH --job-name=vbn_ratematch
#SBATCH --partition=gpu5090        # 新集群分区（纯CPU任务不申请GPU）
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --output=/data2/lishuhua/vbn_output/logs/ratematch_%j.out
#SBATCH --error=/data2/lishuhua/vbn_output/logs/ratematch_%j.err

echo "=== job $SLURM_JOB_ID started at $(date) on $(hostname) ==="
cd /data3/users/lishuhua/vbn_project || exit 1

module load miniforge
source "$(conda info --base)/etc/profile.d/conda.sh" || exit 1
conda activate vbn || exit 1

export MPLBACKEND=Agg
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export RATEMATCH_RUN=1

python --version

echo "=== rate-matched decoding started at $(date) ==="
python -u check_lp_rate.py
status=$?
echo "=== rate-matched decoding finished at $(date), exit code: $status ==="

ls -la /data2/lishuhua/vbn_output/spacetime_figures_ratematch/ 2>&1

exit $status
