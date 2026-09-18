# VBN 提取流水线环境搭建文档

> 目标：在 Linux 服务器上为 `vbn_extraction.py` 搭建可复现的 Python 环境，
> 并通过 Slurm 提交提取任务。本文档记录最终可用配置与踩坑记录。
> 个人工作笔记（含更多中间过程）见 `notes/`，不进 git。

## 环境总览

| 项目 | 值 |
|---|---|
| 服务器 | 单节点 Slurm（登录机即计算节点，分区名 `debug`，128 核 / 257GB / 4×GPU） |
| conda 环境 | `vbn`，Python 3.10.21（`conda activate vbn`） |
| 数据（只读） | `/data2/guozhang/DATA/allen_vbn_cache/` |
| 输出（可写） | `/data/lishuhua/vbn_output/` |
| 全部依赖清单 | `requirements.txt`（pip freeze 导出） |

## 关键版本组合（已实测可用）

| 包 | 版本 | 备注 |
|---|---|---|
| allensdk | 2.16.2 | 先装它，让它自己解析依赖 |
| numpy | 1.23.5 | allensdk 自动约束到 <2 |
| pandas | 1.5.3 | allensdk 自动约束 <1.6 |
| pynwb | 2.8.3 | |
| **hdmf** | **3.14.5** | **必须手动降级**（见坑 3），pip 默认会给 6.x |
| scipy / h5py / tqdm | 1.10.1 / 3.16.0 / 4.70.1 | 脚本直接依赖 |

## 从零复现步骤

```bash
conda create -n vbn python=3.10 -y     # 若环境不存在
conda activate vbn

# 1) 先装 allensdk（必须带 --no-build-isolation，见坑 1）
pip install --no-build-isolation --retries 15 --timeout 120 allensdk

# 2) 关键：把 pip 自动解析出的 hdmf 6.x 降级到 3.14.5（见坑 3）
pip install --no-build-isolation "hdmf==3.14.5"

# 3) 若 hdmf/pynwb 版本变过，必须删掉 pynwb 的 TypeMap 缓存（见坑 4）
rm -f "$(python -c 'import pynwb, pathlib; print(pathlib.Path(pynwb.__file__).parent / "core_typemap.pkl")')"

# 4) 验收
python -c "from allensdk.brain_observatory.ecephys.behavior_ecephys_session import BehaviorEcephysSession"
cd /home/lishuhua/vbn_project && python smoke_test.py   # 应全 PASS
```

## 踩坑记录

### 坑 1：argschema 构建必失败（网络掐断 pip 构建隔离）

- 现象：`pip install allensdk` 卡在 "Installing build dependencies for argschema"，
  报 `Connection broken: IncompleteRead(0 bytes read, ...)`，3 次必现
- 原因：argschema 是纯源码包，pip 构建隔离要临时下载 setuptools/wheel，
  这条到 files.pythonhosted.org 的连接被中间设备掐断（curl 直连却正常）
- 解决：安装时一律带 `--no-build-isolation`，用环境内 setuptools 构建

### 坑 2：国内镜像反而慢

- 阿里云镜像实测 ~30KB/s；默认 PyPI（files.pythonhosted.org 直连）~1MB/s
- 结论：本机走默认 PyPI 源 + `--retries 15 --timeout 120` 即可

### 坑 3：pynwb 2.8.3 × hdmf 6.x 运行时崩溃（验收 A 测不出来）

- 现象：`import allensdk` 正常，但读 NWB 文件时报
  `Could not construct NWBFile object due to: Can't instantiate abstract class
  NWBFile with abstract method external_resources`，异常把整个 GroupBuilder
  树 dump 进日志，真正的错误信息在末尾
- 原因：pip 给 pynwb 2.8.3 解析了 hdmf 6.2.0，运行时抽象方法冲突
- 解决：`pip install "hdmf==3.14.5"`（pip check 无冲突）
- **教训：import 测试通过 ≠ 能解析数据文件，验收必须包含真实读文件**

### 坑 4：pynwb TypeMap 缓存不随依赖版本失效

- 现象：降级 hdmf 后 import pynwb 报
  `AttributeError: Can't get attribute 'MeaningsTable' on hdmf.common.table`
- 原因：`pynwb/core_typemap.pkl` 是首次 import 时生成的 pickle 缓存，
  只检查 pynwb 自身版本号，不感知 hdmf 变化
- 解决：删掉该 pkl，下次 import 自动重建（见复现步骤第 3 步）

## 使用方式

**登录节点只允许轻量操作**（import 测试、冒烟测试、读元数据 csv）。

冒烟测试（秒级，可登录节点跑）：
```bash
conda activate vbn && cd /home/lishuhua/vbn_project && python smoke_test.py
```

正式提取（必须走 Slurm，重计算禁止在登录节点跑）：
```bash
cd /home/lishuhua/vbn_project
mkdir -p /data/lishuhua/vbn_output/logs   # 首次提交前必须执行
sbatch run_extraction.sbatch              # 返回 job id
squeue -u lishuhua                        # 查看状态
# 日志：/data/lishuhua/vbn_output/logs/vbn_extract_<jobid>.out
```

切换提取范围：改 `vbn_extraction.py` PART 0 里
`CONFIG["manual_session_ids"]`（列表=手动精确指定；None=自动筛选模式）。
代码自带断点续跑：已提取成功的 session（有 `_spikes.h5`）会被跳过，
任务中断后直接重新 `sbatch` 同一脚本即可续跑。

## 产物结构

```
/data/lishuhua/vbn_output/
├── session_manifest.csv              # 提取成功的 session 元信息
├── unit_master_table.csv             # 全部合格神经元的元数据大表
├── session_cache/
│   ├── {session_id}_spikes.h5        # 原始 spike times（每神经元一 dataset）
│   ├── {session_id}_trials.csv       # 增强 trial 表
│   ├── {session_id}_behavior.h5      # running / pupil / lick 时间序列
│   └── {session_id}_epochs.csv       # 各 stimulus block 起止时间
└── logs/                             # Slurm 日志
```

## 已知限制

- **LFP 数据本地没有**：session 目录下只有主 nwb，无 probe 级 LFP 文件。
  `extract_lfp=False`（默认）不受影响；要做 LFP 分析需额外下载。
- **退出码不可作为成功判据**：流水线对单 session 失败只警告不报错，
  即使 0 个 session 成功退出码也是 0。判断成败看日志末尾的
  `unit_master_table 共 N 个神经元` 和 session_cache 下的文件数。
- 数据集覆盖：全项目 153 个 ecephys session，本地 98 个；
  自动模式候选 36 个（wt/wt × Familiar/Novel × VISp，本地有 nwb）。

## 单 session 验证记录（2026-09-18，session 1044385384）

sbatch job 44444，40 秒跑完：1290 个合格神经元（21 个脑区，VISp 40 个），
trials 13397 行（change 484），6 个 stimulus block epoch 全部识别正确，
spikes.h5 502MB / trials.csv 3.5MB / behavior.h5 13MB。
