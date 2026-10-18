# 可选：AMD/NVIDIA输出差异诊断

**不参与V8正式放行，也不必先做。** 已按负责人要求移除跨GPU选择/置信度一致性门槛。完整流程见 [AMD恢复文档](AMD_RECOVERY_20261018.md)。旧18项选择一致只表示与历史输出相同，不是18项任务答案全对。

浮点实现、实际算子路径、软件版本或程序错误都可能造成输出变化；现有confidence差异不能单独证明根因或任务成功/失败。NaN/Inf、HTTP和非法输出属于另一类真实故障，仍须检查。

如果后续需要定位，可在已启动的loopback服务上采证：

```bash
source "$PKG1/tools/threads.sh"
"$EVALPY" "$PKG1/tools/collect_numeric_evidence.py" \
  --output "$BASE/numeric_optional_$(date -u +%Y%m%dT%H%M%SZ)"
```

36次本地推理、18组first/repeat，保存完整概率、读出logits、token/mask和读出输入指纹、运行时/实际内核路径。不运行机器人、不调用付费API、不生成验收PASS，可压缩目录回传，无需提供SSH或密钥。

两端采证后，在CPU离线比较：

```bash
"$EVALPY" "$PKG1/tools/compare_numeric_evidence.py" \
  --reference "/实际/numeric_nvidia_目录" \
  --candidate "/实际/numeric_amd_目录" \
  --output "$BASE/numeric_optional_comparison_$(date -u +%Y%m%dT%H%M%SZ).json"
```

工具检查回执摘要和输入顺序，报告概率、选择、confidence、重复推理、读出及独立softmax校准差异。报告中0.001/1e-5只是历史诊断参考，不参与正式入口，不用于判断能力。

token不同先查processor/tokenizer/模板；token相同而读出输入不同，查backbone及DeltaNet/FLA/卷积/SDPA路径；读出输入相同而logits不同，查readout权重/矩阵乘法；logits相同而概率不同，查temperature/mask/softmax。指纹本身不能定位首个错误算子。

NVIDIA诊断需独立CUDA环境、相同权重和归档运行时，使用model_service.py的 `--diagnostic-cuda --backend portable`。24GiB不能加载约70GB加缓冲的reference常驻配置。CUDA诊断身份不能用于AMD正式测评；bl12当前无卡，本次未做该GPU对照。
