#!/bin/bash
# ============================================================
# run_spacetime_n36_cum_allunits.sbatch —— 累计窗"神经元上限"口径
# 累计窗模式 + 不扣基线 + 各脑区全部合格神经元（不做 matched-N 抽样）：
# 与 spacetime_figures_n36_cum（matched-N=20 × 10 repeats）唯一变量是
# 神经元数量口径，用于观察最大化利用神经元时累计窗解码的潜力上限。
# 实现：SPACETIME_NMATCH 设为极大值 → decode_with_matched_n 自动走
# "n_units <= N_MATCH → 全用、单次"分支，无需改代码。
#
# 用法：sbatch sbatch_scripts/run_spacetime_n36_cum_allunits.sbatch
# 输出目录独立（spacetime_figures_n36_cum_allunits，不覆盖既有产物）。
# 断点续跑（脑区级）。
# ============================================================
#SBATCH --job-name=vbn_spt36cum_allu
#SBATCH --partition=gpu5090        # 新集群分区（纯CPU任务不申请GPU）
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=48:00:00
#SBATCH --output=/data2/lishuhua/vbn_output/logs/spacetime36cum_allu_%j.out
#SBATCH --error=/data2/lishuhua/vbn_output/logs/spacetime36cum_allu_%j.err

echo "=== job $SLURM_JOB_ID started at $(date) on $(hostname) ==="
cd /data3/users/lishuhua/vbn_project || exit 1

module load miniforge
source "$(conda info --base)/etc/profile.d/conda.sh" || exit 1
conda activate vbn || exit 1

export MPLBACKEND=Agg
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

# n=36（wt/wt）名单，与既有滑窗/累计窗任务一致
export SPACETIME_SESSIONS="1044385384,1044594870,1051155866,1055221968,1055240613,1055403683,1055415082,1062755779,1063010385,1065449881,1065908084,1067588044,1067781390,1071300149,1081079981,1081090969,1081429294,1081431006,1099598937,1104052767,1104297538,1108335514,1108528422,1109889304,1116941914,1117148442,1118324999,1118512505,1119946360,1120251466,1128520325,1128719842,1130113579,1130349290,1139846596,1140102579"
export SPACETIME_OUTDIR="spacetime_figures_n36_cum_allunits"
export SPACETIME_WINDOW_MODE="cumulative"
export SPACETIME_BASELINE_MODE="none"
# 全部合格神经元：N_MATCH 设得比任何脑区的神经元数都大，
# 代码自动"全用、只跑 1 次"（REPEATS 在此分支下不生效）
export SPACETIME_NMATCH=100000

python --version

echo "=== spacetime decoding n=36 (cumulative, no baseline, all units) started at $(date) ==="
python -u spacetime_decoding.py
status=$?
echo "=== spacetime decoding n=36 (cumulative, no baseline, all units) finished at $(date), exit code: $status ==="

ls -la /data2/lishuhua/vbn_output/spacetime_figures_n36_cum_allunits/ 2>&1

exit $status
