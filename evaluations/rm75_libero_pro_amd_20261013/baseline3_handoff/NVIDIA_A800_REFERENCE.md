# NVIDIA A800参考与AMD区别

主要复现入口是 [AMD_MI325X_SETUP.md](AMD_MI325X_SETUP.md)。此页仅记录已测A800环境，不能当作AMD验收。

A800-SXM4-80GB、16CPU配额、120GiB RAM；模型vLLM0.32.0、Torch2.13.0+cu130、Transformers5.17.0，官方BF16＋rank32 LoRA。原生服务使用`serve_decide.py`，seed0、max-num-seqs8、processed_logprobs、prefix caching、mamba-cache-mode align。实际权重显存51.54GiB、服务总显存约74.3GiB。

若另开一台NVIDIA80GB服务器复核，按AMD文档设置独立BASE/SYSTEM，使用同一个`env_amd.sh`限制线程和路径，依次安装系统库、`install_cpu.sh`，但把`install_amd.sh`替换为`install_nvidia.sh`。宿主驱动须支持安装的CUDA13.0用户态。其余固定素材、下载、prepare、precheck、原生推理、三题及正式入口相同。不要在AMD调用此安装器。

原三题 `(26,14)、(0,25)、(43,3)` 分别207.40、69.48、99.39秒，均跑满控制步、任务成功0/3、工程链路和独立审核通过。见 [历史完整报告](validation_a800_20261018/REPORT_BASELINE3_A800_TEST.md)。部分动作有IK不可达保持，不把全部失败仅归因模型。

发布版整合已通过的审核导入顺序修复，新增可迁移环境/模型服务管理、逐回合正式审核、恢复和汇总；控制策略、图像构造、度量动作及IK核心保持原验收版本，见`CORE_PROVENANCE.json`。发布检查和历史证明分开记录，不把未进行的AMD运行宣称为实测。
