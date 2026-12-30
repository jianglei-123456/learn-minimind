# Mission: 从 MiniMind 学会大模型工程

## Why

我是一名程序员，但数学和大模型算法基础较弱。我想以 MiniMind 这个可读、可跑、可改的开源项目为载体，真正掌握大模型从推理到训练的完整工程链路，并最终能独立做出一个自己的垂直领域助手。学习要动手优先、先跑通再补原理，不做纯理论旁观者。

## Success looks like

- 能从干净环境跑通 MiniMind 推理，并讲清「对话模板 → token → logits → 采样 → 自回归生成」的数据流。
- 能读懂并解释 `model_minimind.py`、`lm_dataset.py`、`train_pretrain.py`、`train_full_sft.py` 等核心代码，手算参数量，说明 Dense/MoE 的差异。
- 能在租用的云 GPU 上用 mini 数据复现 MiniMind-3 Zero（Pretrain → SFT），记录 loss、续训，并诚实评估模型效果。
- 能解释并能改 SFT、LoRA、蒸馏、DPO、PPO、GRPO/CISPO、Agentic RL 的训练目标、数据形态与工程代价。
- 能完成一个垂域 LoRA 助手：构造数据、设基线、训练、合并导出、用 OpenAI 兼容接口服务，并做前后对比评估。

## Constraints

- 程序员背景；数学、PyTorch 和大模型算法按需补课，不要求先学完一整套数学课。
- 偏好「先跑通，再补原理」，以实操驱动；每节课要有一个能验证的产出。
- 本机没有 NVIDIA GPU；可以租云 GPU，需要时单独插入云 GPU / Linux 实操内容。
- 课程粒度按「完整能力单元」划分，不按单个文件或函数切碎；学习时间不作为拆课依据。
- 遇到不懂的前置概念，随时在对话中要求插入依赖课（P 系列），补完再回主线。
- 仓库代码以克隆的 `minimind/` 为准，当前固定提交 `6c774d8`（2026-12-17）。

## Out of scope

- 从零预训练千亿级通用大模型，或追逐 SOTA 排行榜。
- 研究级数学证明、论文复现实验的严谨消融。
- MiniMind-V / MiniMind-O / dLM / Linear Attention 等多模态或实验分支（主线完成后可作为选修）。
- vLLM、SGLang、llama.cpp 等推理引擎的深度二次开发（只需理解 MiniMind 如何对接它们）。
