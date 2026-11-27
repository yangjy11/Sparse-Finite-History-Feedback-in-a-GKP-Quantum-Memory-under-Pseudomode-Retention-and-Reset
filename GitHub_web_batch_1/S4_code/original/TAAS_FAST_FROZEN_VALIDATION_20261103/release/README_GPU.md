# 正式实验 GPU 版本：PyTorch 2.8.0 / CUDA 12.8

目标环境为 **Ubuntu 22.04、Python 3.12、PyTorch 2.8.0 + cu128**。
入口仍为 `run_formal.py`，默认选择 CUDA；原 CPU 后端用 `--backend numpy` 显式选择。
本包是 CPU 正式版的独立派生版本，不能混写原来的 `results_formal`。

## 保留的功能和科学设置

- outer seeds：2、24、52；TAAS 与 TAAS-MF 各搜索 24 种结构，共 144 种。
- 每结构训练：原来的零起点、2 轮 × 6 镜像 ES 扰动，原有缓存与候选验证。
- 四方法：TAAS、TAAS-MF、固定标准 sBs、同编码同时间无 QEC。
- 同一基础电路和公共单坐标反馈；TAAS 仅额外允许历史项。
- 联合腔体＋受阻尼伪模动力学；环境保留/每半轮重置两组实验。
- 76 半轮、38 完整周期、共同 H=369.1；完整 Fe(t)、主指标 Fe(H)、辅助 Ae(H)。
- 训练 32/4，测试 96/8；审计 128/8、96/12、128/12 和传播分段加倍。
- 原编码、门序、时间、解码、奖励/选择规则、搜索器、冻结策略和验收门限。
- 全部精确 Born 分支及其联合环境状态；complex128，无裁剪、归一化或降精度。

GPU 负责占时最多的联合态传播和门操作，状态驻留显存；CPU 负责原有搜索、
反馈规则、门参数生成、解码统计、文件输出及独立的小维度物理诊断。
详见 `docs/GPU_IMPLEMENTATION.md`。浮点执行顺序改变，不能承诺逐位相同或
数值几乎打平时最终选中完全相同的候选，但没有修改任何选择规则。

## AutoDL 安装

**需要正常开机并分配 GPU，不能用只有 0.5 核/2 GB 的无卡模式。**
选择上述镜像，上传并解压本包，在包含 `run_formal.py` 的目录执行：

```bash
bash scripts/install_autodl_gpu.sh
python run_formal.py --stage verify
python run_formal.py --stage gpu-check --output results_gpu_validation
```

安装脚本使用官方 CUDA 12.8 wheel：

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-gpu.txt
```

如果镜像已安装正确的 torch，pip 会复用它。`doctor` 检查实际 torch/CUDA 版本、
GPU 可用性和显存，不会静默退回 CPU。`nvidia-smi` 显示的是驱动能力；
本包检查的是 `torch.version.cuda == '12.8'`。

## 后台执行完整实验

```bash
mkdir -p logs
nohup bash scripts/run_autodl_gpu.sh > logs/gpu.log 2>&1 < /dev/null &
echo $! > logs/gpu.pid
tail -n 80 -f logs/gpu.log
```

启动脚本先检查环境、运行 CPU/GPU 数值对照，再执行两种环境的完整正式流程。
`flock` 防止同一脚本重复写结果。断开 SSH/关闭网页后仍运行，实例必须保持开机。
按 Ctrl+C 退出 `tail` 不会停止后台任务。

也可直接前台运行仅保留环境的主实验：

```bash
python -u run_formal.py --backend cuda --scenario retained --stage all \
  --output results_formal_gpu --workers 1 --eval-workers 1 \
  --gpu-rhs-batch 4 --blas-threads 1
```

`--scenario both` 依次运行 retained 和 reset 并导出成对环境对照。
单 GPU 强制训练/评估各一个进程，避免多个进程重复占满显存；不改变 3 个 seed。
`--gpu-rhs-batch` 是内部独立参考/辅助比特矩阵块批量，不是减少结构、轨迹或 Born 分支。
默认 4；减为 1 可降低传播工作区显存，最大 16。数值模式保留 complex128。

## 查看状态和续跑

```bash
tail -n 80 logs/gpu.log
nvidia-smi
cat /sys/fs/cgroup/memory.max
cat /sys/fs/cgroup/memory.current
```

内存要查看容器配额，不能把 `free -h` 的宿主机总量当作自己的额度。
高维审计仍需足够的系统内存和显存；本包记录每次评估的显存峰值。
先在目标机器做探针来决定资源，而不是根据显存总量猜测完整实验可运行性。

```bash
python run_formal.py --stage benchmark --output gpu_timing
```

该命令比较完全相同的 CPU/GPU 工作负载，包含训练、主测试和最大审计尺寸，
分别记录初始化、冷启动和引擎复用时间。只有少量半轮，不是正式实验结果。

中断后确认旧任务已停止，用同一 GPU 代码/配置/输出目录重启原命令。
完成的结构和评估可复用，未完成的一次传播或整个预检会重算。
**旧 CPU 版本的检查点不能直接当作新 GPU 版本的检查点使用。**
科学配置或源码改变时需新输出目录；仅调整 RHS 批量或关闭 CUDA Graph 不改预算。

所有原阶段继续支持：doctor、verify、diagnose、smoke、preflight、search、test、audit、report、all；
新增 gpu-check。`--stage smoke --scenario both --output results_smoke_gpu` 跑小维度完整流程，
明确标注接口测试，不作为论文性能结果。独立环境诊断继续由 CPU SciPy 计算。

## 结果和验收

`results_formal_gpu/retained`、`reset` 包含 REPORT.md、summary.json、Fe_full_curves.csv、
方法汇总、种子成对差、搜索预算、完整原始记录、AUDIT.json 及 WORKFLOW_COMPLETED.json。
根目录包含 retained_vs_reset_paired.csv 和 paired_environment_summary.json。
原绘图和所有检查功能均保留。

退出码 0：阶段完成且适用验收通过；2：正式流程保留结果但数值验收未通过；
其他非零码：异常。137 通常表示被 SIGKILL，需查内存/显存和平台日志。
流程完成不等于数值收敛，GPU 加速不代表 TAAS 必然胜出。

## 验证范围

原 CPU 回归记录和以前的小批次数据仍在 validation 中，并保留旧范围标记。
本版本的新证据位于 `validation/gpu_port_20261030/`，以打包验证报告列出的
实际完成项目为准。原配置文件保持逐字节一致。完整 76 半轮、所有 seed 和
全部高维审计的正式实验没有因本次代码移植而宣称已经跑完。

本地 GPU 测试平台与 AutoDL 的 Ubuntu 目标平台分开记录；用户应在自己的
AutoDL 实例执行 `gpu-check` 和 `benchmark`，确认安装、精度与资源额度。
