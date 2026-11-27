# AutoDL 显存续跑

适用于已有 `results_cavity_recovered/MAIN_RESULTS_PROVISIONAL.json` 的实例。保留原实验目录以及旁边的 TAAS_CAVITY_RECOVERY_20261106 目录。原审计在 retained TAAS seed 2，N=384、P=8 的联合态重排处遇到 CUDA OOM。

上传并运行：

```bash
cd /root/autodl-tmp
unzip TAAS_VRAM_RECOVERY_20261107.zip
cd TAAS_FAST_FROZEN_VALIDATION_20261103
nohup python -u ../TAAS_VRAM_RECOVERY_20261107/run_vram.py --project "$PWD" > logs/vram_recovery.log 2>&1 &
echo $! > vram_recovery.pid
tail -n 40 -f logs/vram_recovery.log
```

前一个实验进程退出后启动一次。运行入口调用原腔体审计并核验缓存。对于大联合态（N×P ≥ 2560），噪声按旁观自由度的矩阵块传播，门操作按伪模索引分批执行。环境与控制器的全部未归一化分支仍参与求和。非活动分支保存在主存，当前分支的门、噪声、分支相加和读出使用 GPU complex128。该调度增加主存占用和传输时间。

沿用 results_cavity_recovered 内的案例、已提交周期检查点和数值门限。补丁的代码指纹记录在 execution_profiles 目录，新执行的大案例在 evaluation.json 的 numerical_diagnostics 中记录执行方式。以前的 STOPPED.json 可用来追溯此前的中断。本次运行进度见 logs/vram_recovery.log，最终结果见 results_cavity_recovered/FAST_VALIDATION_ACCEPTED.json。

gpu_validation.json 含本机 CUDA 对照结果，包括从原实现的周期检查点续算，以及 N=64/P=4 的峰值显存对照。目标机器正式尺寸的显存峰值随策略和截断变化。
