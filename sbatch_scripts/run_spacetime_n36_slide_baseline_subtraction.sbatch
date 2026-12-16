#!/bin/bash
# ============================================================
# run_spacetime_n36_slide_baseline_subtraction.sbatch —— 2×2 析因最后一格
# 滑窗模式 + 逐试次扣基线（SPACETIME_BASELINE_MODE=subtract_trial）：
# 与 spacetime_figures_n36_slide（滑窗无基线）唯一变量是基线扣除。
# 机制预言：扣除噪声注入量 ∝ 窗长，滑窗仅 20ms（累计窗末端 250ms 的
# 1/12.5），故丘脑峰值应几乎不受影响——若成立则"噪声随窗长放大"
# 的机制叙事闭环（见 notes/丘脑change衰减排查_2026-12-08.md）。
#
# 用法：sbatch sbatch_scripts/run_spacetime_n36_slide_baseline_subtraction.sbatch
# 输出目录独立（spacetime_figures_n36_slide_baseline_subtraction）。
# 规模同 n36 滑窗任务；断点续跑（脑区级）。
# ============================================================
#SBATCH --job-name=vbn_spacetime36sli_bs
#SBATCH --partition=gpu5090        # 新集群分区（纯CPU任务不申请GPU）
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=48:00:00
#SBATCH --output=/data2/lishuhua/vbn_output/logs/spacetime36sli_bs_%j.out
#SBATCH --error=/data2/lishuhua/vbn_output/logs/spacetime36sli_bs_%j.err

echo "=== job $SLURM_JOB_ID started at $(date) on $(hostname) ==="
cd /data3/users/lishuhua/vbn_project || exit 1

module load miniforge
source "$(conda info --base)/etc/profile.d/conda.sh" || exit 1
conda activate vbn || exit 1

export MPLBACKEND=Agg
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

# n=36（wt/wt）名单，与既有任务一致
export SPACETIME_SESSIONS="1044385384,1044594870,1051155866,1055221968,1055240613,1055403683,1055415082,1062755779,1063010385,1065449881,1065908084,1067588044,1067781390,1071300149,1081079981,1081090969,1081429294,1081431006,1099598937,1104052767,1104297538,1108335514,1108528422,1109889304,1116941914,1117148442,1118324999,1118512505,1119946360,1120251466,1128520325,1128719842,1130113579,1130349290,1139846596,1140102579"
export SPACETIME_OUTDIR="spacetime_figures_n36_slide_baseline_subtraction"
export SPACETIME_WINDOW_MODE="sliding"
export SPACETIME_BASELINE_MODE="subtract_trial"

python --version

echo "=== spacetime decoding n=36 (sliding, baseline-subtracted) started at $(date) ==="
python -u spacetime_decoding.py
status=$?
echo "=== spacetime decoding n=36 (sliding, baseline-subtracted) finished at $(date), exit code: $status ==="

ls -la /data2/lishuhua/vbn_output/spacetime_figures_n36_slide_baseline_subtraction/ 2>&1

exit $status
