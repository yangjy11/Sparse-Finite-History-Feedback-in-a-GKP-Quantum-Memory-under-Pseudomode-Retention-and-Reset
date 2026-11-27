# 无QEC伪模截断修正后的续跑入口

依赖已解压的 TAAS_FAST_FROZEN_VALIDATION_20261103，以及其中原始 results_fast、独立检查 results_noqec_bath_probe。使用此前安装通过的 Python 3.12 / PyTorch 2.8.0+cu128 环境。

这是明确记录的新评估协议，不更改原正式物理引擎、冻结策略、训练、时间跨度或误差门限。QEC方法继续用P=4作为主设置、P=8复核；无QEC改用P=8作为主设置、P=12复核。两种方法的数值截断维数不同，必须分别收敛，汇总每行明确记录Np。这不是改变物理环境参数。原P=4无QEC拒绝记录保留。

## 运行

把本ZIP上传至 /root/autodl-tmp，确认其他实验进程已退出后：

```bash
cd /root/autodl-tmp
unzip TAAS_FAST_RECOVERY_20261105.zip
cd TAAS_FAST_FROZEN_VALIDATION_20261103
mkdir -p logs
nohup bash ../TAAS_FAST_RECOVERY_20261105/run_recovered.sh "$PWD" --stage all > logs/recovered.log 2>&1 &
echo $! > recovered.pid
tail -n 60 -f logs/recovered.log
```

不要重新运行旧 run_autodl_fast.sh，也不要覆盖旧目录中的Python文件。续跑脚本在自己的目录内导入原引擎。一次只运行一个进程。上述启动命令在确认旧进程退出后可重复，自动复用新结果和恢复周期检查点；重启时可换日志文件名保留此前日志。

## 复用和阶段

先严格核对源代码、两个源协议和冻结输入；复用每个完整案例前检查case合同、文件SHA256、物理配置，重新计算边界和物理性诊断。只复制小型evaluation/snapshots JSON到 results_fast_recovered，记录来源和哈希。原目录不写入、不删除、不重标记失败案例，不复制无QEC的P=4失败检查点。

1. preflight：两种环境都先检查无QEC的五档设置：320/8、320/12、384/8、384/12、320/8分区加倍；主设置采样2→4，必要时8。已有320/8和320/12直接核验复用。固定sBs预检也重新汇总，已完成结果直接复用。
2. main：两种环境共22个案例，原16个策略/基线加6个冻结历史项置零消融，产生 MAIN_RESULTS_PROVISIONAL.json。按用户贴出的进度，尚有12个主评估案例未完成，实际以文件核验为准。
3. audit：所有22个案例均检查五档设置和采样收敛；固定sBs主/双增大设置保留强制4→8检查。仅全部通过才产生 FAST_VALIDATION_ACCEPTED.json，numerical_acceptance_passed=true。

all按顺序执行。--stage main在主结果生成后退出；--stage audit继续完成审计，前面已完成案例自动复用。preflight/main正常退出不是全实验接受。新输出统一位于原实验目录的 results_fast_recovered。旧 results_fast/STOPPED.json 留作真实历史记录，不代表新进程失败。

## 证据边界

用户提供的独立探针日志表明，两种环境的P8/P12检查均通过；retained完整Fe曲线最大差4.0023540037736893e-14，reset为2.220446049250313e-15。这仅支持已检查配置的伪模收敛，仍需本脚本中的其他审计。不能据此声称TAAS优于MF。

交付检查包含合成流程成功/失败测试，以及真实已完成sBs结果的复用和篡改拒绝测试。此续跑入口未在本机执行新的大尺寸GPU科学实验；物理运算直接复用此前已验证的原引擎和周期续算实现。完整耗时、显存需求以目标机器为准。
