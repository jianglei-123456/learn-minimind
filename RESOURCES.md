# MiniMind 与大模型工程 Resources

## Knowledge

- [Repo: jingyaogong/minimind（本工作区 `minimind/`，提交 `6c774d8`）](https://github.com/jingyaogong/minimind)
  主教材。README 覆盖模型结构、数据格式、Pretrain/SFT/蒸馏/LoRA/DPO/PPO/GRPO/CISPO/Agentic RL 与部署；代码全部原生 PyTorch。适用：几乎每课的主源。
- [Code: `model/model_minimind.py`](https://github.com/jingyaogong/minimind/blob/master/model/model_minimind.py)
  模型唯一真相源：RMSNorm、RoPE/YaRN、Attention（含 GQA/QK-Norm/KV Cache）、SwiGLU、MoE、CausalLM 与 `generate`。适用：L03–L07。
- [Docs: PyTorch "Learn the Basics"](https://pytorch.org/tutorials/beginner/basics/intro.html)
  PyTorch 官方入门教程，只看 Tensors、Autograd、Optimizing Model Parameters 三节即可。适用：P01、L08；细节 API 查 [官方文档](https://pytorch.org/docs/stable/index.html)。
- [Video: 3Blue1Brown — "Essence of linear algebra"](https://www.3blue1brown.com/topics/linear-algebra)
  线性代数的几何直觉动画系列；重点看 vectors、linear transformations and matrices、matrix multiplication as composition。适用：P02、L04、L10。
- [Course: MIT OCW 18.06 Linear Algebra](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/)
  Gilbert Strang 的系统线性代数课；P02 只需第 1–5 讲（消元、矩阵乘法、逆、LU、转置与置换），秩与低秩可回看后面讲最小二乘与 SVD 的章节。
- [Code: `dataset/lm_dataset.py`](https://github.com/jingyaogong/minimind/blob/master/dataset/lm_dataset.py)
  五种数据集的构造与 mask 规则。适用：L02、L08、L09、L12–L15。
- [Discussion #611: 模型的 generate 方法说明](https://github.com/jingyaogong/minimind/discussions/611)
  作者解释自定义 `generate` 循环。适用：L01、L07 学完后对照阅读。
- [Video: Andrej Karpathy — "Let's build GPT: from scratch, in code, spelled out"](https://www.youtube.com/watch?v=kCc8FmEb1nY)
  从零手写 decoder-only Transformer 与自回归训练的经典课程。适用：L04、L05、L07、L08 的直觉补充；先看本课对应片段，不必一次看完。
- [Video: Andrej Karpathy — "Let's build the GPT Tokenizer"](https://www.youtube.com/watch?v=zduSFxRajkE)
  BPE、字节级分词、特殊 token 的深入讲解。适用：L02。
- [Book: Jurafsky & Martin, *Speech and Language Processing* (3rd ed. draft)](https://web.stanford.edu/~jurafsky/slp3/)
  权威 NLP 教材，第 2–3 章覆盖分词、n-gram 与语言模型。适用：L02、L08 以及 P03。
- [Paper: Vaswani et al., "Attention Is All You Need" (2017)](https://arxiv.org/abs/1706.03762)
  Transformer 原始论文。适用：L04 学完后读第 3 节，建立「工程实现 ↔ 论文符号」对应。
- [Paper: Zhang & Sennrich, "Root Mean Square Layer Normalization" (2019)](https://arxiv.org/abs/1910.07467)
  RMSNorm 原始论文，篇幅很短。适用：L05。
- [Paper: Shazeer, "GLU Variants Improve Transformer" (2020)](https://arxiv.org/abs/2002.05202)
  SwiGLU 来源，适合学完 L05 后扫一眼。
- [Paper: Su et al., "RoFormer: Enhanced Transformer with Rotary Position Embedding" (2021)](https://arxiv.org/abs/2104.09864)
  RoPE 原始论文；YaRN 可继续读 [Peng et al., 2023](https://arxiv.org/abs/2309.00071)。适用：L04、L07。
- [Paper: Shazeer et al., "Switch Transformers" (2021)](https://arxiv.org/abs/2101.03961) 与 [Mixtral of Experts (2024)](https://arxiv.org/abs/2401.04088)
  MoE 路由与负载均衡的经典参考。适用：L06；不必通读，重点看 routing/load balancing。
- [Paper: Hinton et al., "Distilling the Knowledge in a Neural Network" (2015)](https://arxiv.org/abs/1503.02531)
  知识蒸馏开山论文，温度缩放与软标签。适用：L11。
- [Paper: Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models" (2021)](https://arxiv.org/abs/2106.09685)
  LoRA 原始论文。适用：L10。
- [Paper: Rafailov et al., "Direct Preference Optimization" (2023)](https://arxiv.org/abs/2305.18290)
  DPO 原始论文，目标函数与推导都清晰。适用：L12。
- [Paper: Schulman et al., "Proximal Policy Optimization Algorithms" (2017)](https://arxiv.org/abs/1707.06347)
  PPO 原始论文。适用：L14。
- [Paper: Schulman et al., "High-Dimensional Continuous Control Using Generalized Advantage Estimation" (2015)](https://arxiv.org/abs/1506.02438)
  GAE 原始论文。适用：L14。
- [Paper: Shao et al., "DeepSeekMath" (2024)](https://arxiv.org/abs/2402.03300)
  GRPO 出处，重点读第 4 节。适用：L13。
- [Paper: "CISPO: Clipped Importance Sampling Policy Optimization" (2025)](https://huggingface.co/papers/2506.13585)
  CISPO 原始论文，配合仓库 `train_grpo.py` 的 `loss_type="cispo"` 阅读。适用：L13。
- [Paper: "Qwen3 Technical Report" (2025)](https://arxiv.org/abs/2505.09388)
  MiniMind-3 主线对齐的 Qwen3 生态参考；了解 QK-Norm、GQA、MoE 等设计取舍。适用：L04、L06。
- [Docs: ModelScope 模型页 `gongjy/minimind-3`](https://www.modelscope.cn/models/gongjy/minimind-3) 与 [PyTorch 权重页](https://www.modelscope.cn/models/gongjy/minimind-3-pytorch)
  国内下载模型/权重。适用：L01、L18。
- [Docs: ModelScope 数据集页 `gongjy/minimind_dataset`](https://www.modelscope.cn/datasets/gongjy/minimind_dataset/files)
  `pretrain_t2t_mini.jsonl`、`sft_t2t_mini.jsonl`、`rlaif.jsonl` 等数据文件。适用：L08、L09、L13–L15、L18。

## Wisdom (Communities)

- [MiniMind GitHub Discussions](https://github.com/jingyaogong/minimind/discussions)
  项目官方讨论区，作者与贡献者常驻。适用：跑不通、想确认某个实现意图、分享复现实验。提问时附上提交号、命令、完整报错和最小复现。
- [MiniMind GitHub Issues](https://github.com/jingyaogong/minimind/issues)
  适合报 bug、查已知环境问题（如 Windows/依赖冲突）。先搜再发。
- [r/LocalLLaMA](https://www.reddit.com/r/LocalLLaMA/)
  小模型、量化、本地推理的高信号社区。适用：部署选型、硬件/量化经验；发帖前先读规则。
- 尚未加入任何社区；用户未拒绝社区建议。等完成第一个可展示成果（如垂域 LoRA 或 Zero 复现）后再推荐去分享，避免空手提问。

## Gaps

- 本工作区还没有成体系的数学前置课；P01–P11 是按需插入的补课清单，不预先囤积，目前已上线 P01（PyTorch 最小实践）与 P02（向量、矩阵与线性变换）。
- 官方未提供「从零到全链路」的逐课练习与自动判题；本工作区的 `labs/` 与 HTML 课需要自建。
- 仓库默认的 RLAIF 奖励模型是外部的 `internlm2-1_8b-reward`，不在 MiniMind 仓库内；云 GPU 显存与下载成本需在 L13 开课前核实。
- 暂无中文的、按代码版本持续更新的高质量视频系列；主要以仓库源码 + 原始论文 + Karpathy 课程为准。
