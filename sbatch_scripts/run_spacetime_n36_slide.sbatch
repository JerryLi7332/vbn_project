#!/bin/bash
# ============================================================
# run_spacetime_n36.sbatch —— 故事线 A：时空解码地图扩样（n=36, wt/wt）
#
# 用法：sbatch run_spacetime_n36.sbatch
# 与 run_spacetime.sbatch（n=14）同管线、同参数，仅换 session 名单
# 与输出目录（SPACETIME_OUTDIR=spacetime_figures_n36_slide，不覆盖 n=14 产物）。
# 规模约为 n=14 的 2.6 倍，预计 2 天以上；5h 限额被杀后直接重新
# sbatch，断点续跑会跳过已完成 session/脑区。
# ============================================================
#SBATCH --job-name=vbn_spacetime36
#SBATCH --partition=gpu5090        # 新集群分区（纯CPU任务不申请GPU）
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --output=/data2/lishuhua/vbn_output/logs/spacetime36_%j.out
#SBATCH --error=/data2/lishuhua/vbn_output/logs/spacetime36_%j.err

echo "=== job $SLURM_JOB_ID started at $(date) on $(hostname) ==="
cd /data3/users/lishuhua/vbn_project || exit 1

module load miniforge
source "$(conda info --base)/etc/profile.d/conda.sh" || exit 1
conda activate vbn || exit 1

export MPLBACKEND=Agg
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

# n=36（wt/wt）名单，来自 session_manifest.csv
export SPACETIME_SESSIONS="1044385384,1044594870,1051155866,1055221968,1055240613,1055403683,1055415082,1062755779,1063010385,1065449881,1065908084,1067588044,1067781390,1071300149,1081079981,1081090969,1081429294,1081431006,1099598937,1104052767,1104297538,1108335514,1108528422,1109889304,1116941914,1117148442,1118324999,1118512505,1119946360,1120251466,1128520325,1128719842,1130113579,1130349290,1139846596,1140102579"
export SPACETIME_OUTDIR="spacetime_figures_n36_slide"

python --version

echo "=== spacetime decoding n=36 started at $(date) ==="
python -u spacetime_decoding.py
status=$?
echo "=== spacetime decoding n=36 finished at $(date), exit code: $status ==="

ls -la /data2/lishuhua/vbn_output/spacetime_figures_n36_slide/ 2>&1

exit $status
