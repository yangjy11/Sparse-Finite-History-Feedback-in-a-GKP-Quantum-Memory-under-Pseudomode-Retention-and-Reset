# 无 QEC 伪模截断独立检查

用于 retained/no_qec_same_time 在 P=4、第6半周期出现 bath_peak=1.7734985513740607e-6 的情况。该值超过原门限1e-6，原程序停止符合设计。此脚本不修改或删除原 results_fast、原合同、冻结策略或门限；不将原失败记录改为通过。

本脚本只调用已交付引擎，单独评估两种环境的无QEC基线：N=320、P=8/12、完整76半周期，每噪声段采样2份。逐案例检查腔体/伪模边界和物理性，然后比较两种P的完整过程/泄漏曲线，门限1e-4。独立结果保存在实验目录的 results_noqec_bath_probe。

```bash
cd /root/autodl-tmp
unzip TAAS_NOQEC_BATH_PROBE_20261105.zip
cd TAAS_FAST_FROZEN_VALIDATION_20261103
mkdir -p logs
nohup python -u ../TAAS_NOQEC_BATH_PROBE_20261105/probe_noqec_bath.py --project "$PWD" > logs/noqec_bath_probe.log 2>&1 &
tail -n 60 -f logs/noqec_bath_probe.log
```

使用原安装通过的Python环境。原正式进程应已退出；不要同时运行多个任务。运行时不更改任何原代码文件，否则原合同续跑会不匹配。相同命令可在运行故障解决后续算；数值拒绝不应靠删除REJECTED文件绕过。

只有生成 BATH_PROBE_PASSED.json 且 bath_probe_passed=true 才说明此项检查通过。脚本不会自动恢复原 --stage all，也不会生成全实验接受文件。P=8或12是否充分由实际结果决定；本机未执行这些大尺寸新实验。后续还需按明确的新协议整合无QEC的腔体、分区、采样检查，并继续其他冻结策略评估。
