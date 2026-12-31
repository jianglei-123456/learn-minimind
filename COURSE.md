# MiniMind 学习路线图

> 规则：主线共 18 课，每一课是一个**完整能力单元**（一个能独立跑通或讲清的小系统），不是「一个文件一课 / 一个函数一课」。学习时间不计入拆分依据。先跑通，再回头补原理。卡住时在对话里要求「插入 Pxx」即可先补依赖，再回主线。
>
> 状态：**L01–L03 已上线**，L04–L18 待开课（学完当前课再写下一课）；按需补课 **P01–P02 已上线**，P03–P11 待按需落成。

## 主线课程总览

| 编号 | 阶段 | 课程 | 学完能做什么（可验证产出） | 主要源码 | 直接依赖 | 可补的 P 课 |
|---|---|---|---|---|---|---|
| **L01** | 0 跑起来 | [让 MiniMind 开口说话](lessons/0001-run-minimind-inference.html) | 跑通推理；讲清「对话模板 → token → logits → 概率 → 下一个 token → 拼回输入」的闭环，并读懂追踪脚本输出 | `eval_llm.py`、`model_minimind.py`、`tokenizer_config.json` | 无 | P01、P03 |
| **L02** | 1 看懂模型 | [Tokenizer 与对话模板](lessons/0002-tokenizer-and-chat-template.html) | 能把任意多轮/工具/思考消息变成 token id，解释 BPE、特殊 token、`apply_chat_template` 与角色边界、assistant-only 标签 | `tokenizer_config.json`、`train_tokenizer.py`、`lm_dataset.py` | L01 | P01 |
| **L03** | 1 看懂模型 | [模型骨架与参数账本](lessons/0003-model-skeleton-and-parameter-ledger.html) | 画出 `input_ids → embedding → 8×Block → norm → lm_head` 的形状流；手算并核对 63.91M 参数与权重绑定 | `model_minimind.py` | L02 | P01、P02 |
| L04 | 1 看懂模型 | 自注意力、GQA 与 RoPE | 手写单头 scaled dot-product attention；解释 causal mask、QK-Norm、8Q/4KV 的 GQA、RoPE/YaRN | `Attention`、`precompute_freqs_cis`、`repeat_kv` | L03 | P02、P03、P07 |
| L05 | 1 看懂模型 | 前馈网络、RMSNorm 与残差 | 解释 Pre-Norm 残差块、RMSNorm、SwiGLU 三个投影各自作用，并用小张量验证数值 | `RMSNorm`、`FeedForward`、`MiniMindBlock` | L03 | P03、P05 |
| L06 | 1 看懂模型 | MoE 专家路由与负载均衡 | 讲清 top-1 路由、`norm_topk_prob` 直通估计、aux loss 与 198M-A64M 的含义；核对 MoE 参数账本 | `MOEFeedForward`、`get_model_params` | L05 | P03、P05 |
| L07 | 1 看懂模型 | 解码、采样与 KV Cache | 改写一个最小自回归循环；对比 greedy / temperature / top-k / top-p / repetition penalty；解释 prefill、decode、KV Cache | `generate`、`eval_llm.py` | L01、L04 | P03 |
| L08 | 2 训练主线 | 预训练最小闭环 | 用 1–2 条样本过拟合：看懂 `shift`、交叉熵、backward、AdamW、余弦学习率、梯度累积/裁剪、混合精度、checkpoint 与续训 | `train_pretrain.py`、`PretrainDataset`、`trainer_utils.py` | L03 | P01、P04、P05、P06、P09 |
| L09 | 2 训练主线 | SFT 与标签遮罩 | 解释并验证 `assistant` 段才算 loss 的 mask 生成；看懂多轮、system、思考标签、工具样本如何进入 `train_full_sft.py` | `train_full_sft.py`、`SFTDataset`、`generate_labels` | L08、L02 | P03、P05 |
| L10 | 3 后训练工具箱 | LoRA 与模型合并导出 | 讲清低秩增量与冻结基模；跑小规模 LoRA；把 base + LoRA 合并并导出为 Transformers 模型 | `model_lora.py`、`train_lora.py`、`convert_model.py` | L09 | P02 |
| L11 | 3 后训练工具箱 | 知识蒸馏 | 解释黑盒 vs 白盒蒸馏；读懂 CE + KL、温度 T、alpha、教师/学生 logits 截断，并跑通小规模蒸馏 | `train_distillation.py` | L09 | P03 |
| L12 | 3 后训练工具箱 | DPO 直接偏好优化 | 解释 chosen/rejected、参考模型、序列 log-prob、beta 与 `logsigmoid`；跑通 DPO 并对比 SFT 前后 | `train_dpo.py`、`DPODataset` | L09 | P03、P08 |
| L13 | 3 后训练工具箱 | RLAIF：GRPO 与 CISPO | 讲清 rollout → reward → 组内优势 → ratio/clip/KL；解释 CISPO 与 GRPO 的差异；跑通小规模训练 | `train_grpo.py`、`rollout_engine.py`、`RLAIFDataset` | L09、L07 | P03、P08 |
| L14 | 3 后训练工具箱 | PPO、Critic 与 GAE | 讲清 actor/critic、GAE、value loss、clip、多轮 mini-batch 更新与 KL early-stop；对比 PPO vs GRPO | `train_ppo.py`、`rollout_engine.py` | L13 | P08 |
| L15 | 3 后训练工具箱 | Agentic RL 与 Rollout 引擎 | 走通多轮工具调用轨迹、轨迹奖励构成、响应 mask/logp 对齐、`torch`/SGLang rollout 解耦；跑通工具调用评测 | `train_agent.py`、`rollout_engine.py`、`eval_toolcall.py` | L13、L14、L02 | P08 |
| L16 | 4 实战交付 | 评测、转换与服务 | 能设计一个可信的小评测；做 torch↔Transformers 转换、LoRA 合并、OpenAI 兼容 API 服务与流式/工具输出检查 | `eval_llm.py`、`convert_model.py`、`serve_openai_api.py`、`web_demo.py` | L10、L09 | P10、P11 |
| L17 | 4 实战交付 | 实战 A：垂域 LoRA 助手 | 自造 200–500 条领域对话，建立基线，训练 LoRA，合并导出，用 API 服务，并给出前后对比报告 | L10/L16 代码 + 自建数据 | L09、L10、L16 | P10、P11 |
| L18 | 4 实战交付 | 实战 B：从零复现 Zero | 在租用 GPU 上用 mini 数据跑 Pretrain → SFT（自主加练 DPO/GRPO），保存 loss 曲线、checkpoint，提交复现报告与失败分析 | `train_pretrain.py`、`train_full_sft.py`、`train_grpo.py`、`train_dpo.py` | L08–L16 | P09、P11 |

> 说明：L11–L15 是「后训练方法工具箱」，并非 L16 的前置；但 L14 依赖 L13，L15 依赖 L13+L14。若先走路线 A，可在 L10 后直接进入 L16/L17，之后再回来补 L11–L15。

## 依赖关系图

```mermaid
flowchart LR
  L01[L01 跑通生成] --> L02[L02 Tokenizer/模板]
  L02 --> L03[L03 骨架与参数]
  L03 --> L04[L04 注意力/GQA/RoPE]
  L03 --> L05[L05 FFN/RMSNorm/残差]
  L05 --> L06[L06 MoE 路由]
  L04 --> L07[L07 解码与采样]
  L03 --> L08[L08 预训练闭环]
  L02 --> L09[L09 SFT 与 mask]
  L08 --> L09
  L09 --> L10[L10 LoRA 与导出]
  L09 --> L11[L11 蒸馏]
  L09 --> L12[L12 DPO]
  L09 --> L13[L13 GRPO/CISPO]
  L07 --> L13
  L13 --> L14[L14 PPO/GAE]
  L13 --> L15[L15 Agentic RL]
  L14 --> L15
  L10 --> L16[L16 评测/转换/服务]
  L09 --> L16
  L16 --> L17[L17 垂域 LoRA 实战]
  L09 --> L17
  L10 --> L17
  L08 --> L18[L18 从零复现 Zero]
  L16 --> L18
```

## 按需补充池（P 系列）

这些不是主线必学。**在学习某课时如果概念卡住，就在对话里说「插入 Pxx」**；我会先用尽量少的数学和可运行的小例子补这一块，再带你回到原来的主线位置。

| 编号 | 按需补充课 | 什么时候插入 | 最小内容 |
|---|---|---|---|
| **P01** | [PyTorch 最小实践](lessons/p01-pytorch-minimum.html) | L01 的 `.shape` 看不懂；L03/L08 读 `nn.Module` 吃力 | 张量创建、shape/dtype/device、矩阵乘法、softmax、`nn.Linear`/`nn.Embedding`、`backward()`、`no_grad` |
| **P02** | [向量、矩阵与线性变换](lessons/p02-vectors-and-matrices.html) | L03 参数形状、L04 的 QK^T、L10 的低秩分解发懵 | 点积、矩阵乘法、转置、外积、范数、秩、低秩分解的几何直觉 |
| P03 | 概率、Softmax 与交叉熵 | L01 logits 变概率、L04 权重、L08 loss、L11 KL、L13 ratio 不清楚 | 条件概率、log、softmax、交叉熵、困惑度、KL、采样与数值稳定 |
| P04 | 导数、梯度下降与 AdamW | L08 看到 `backward()`、学习率、梯度裁剪、累积步数没感觉 | 导数与链式法则直觉、梯度、SGD → AdamW、学习率与 cosine schedule、梯度裁剪/累积 |
| P05 | 神经网络训练基础 | L05/L08/L09 对激活、归一化、残差、过拟合没有框架 | 神经元与层、激活函数、残差连接、归一化、训练/验证、欠拟合/过拟合、dropout |
| P06 | 反向传播与计算图 | 不理解 loss 如何影响每个参数；看不懂 `detach`/`no_grad` | 计算图、链式法则、线性层/softmax/attention 的梯度形状、梯度累加与冻结 |
| P07 | Attention 与 Transformer 直觉 | L04 一上来就是 Q/K/V、causal mask、multi-head、position | 把文本变成向量；注意力=加权查表；Q/K/V 直观；causal mask 的必要性；多头与位置编码；为何替代 RNN |
| P08 | 强化学习基础 | L12/L13/L14/L15 的 policy、reward、advantage、ratio、KL 不清楚 | 状态/动作/策略/轨迹/奖励/回报、value 与 advantage、on-policy/off-policy、importance sampling、policy gradient、PPO clip、KL 约束、奖励稀疏与 reward hacking |
| P09 | 混合精度、显存与 DDP | L08 的 `autocast`/`GradScaler`、`DistributedDataParallel`；L18 租卡前 | fp32/fp16/bf16、autocast、loss scaling、显存估算、梯度累积 vs batch size、DDP 数据并行、checkpoint 续训 |
| P10 | 语言模型评测 | L16/L17 设计对比实验、写结论时 | loss/PPL/BPB、准确率、可验证奖励、LLM-as-judge、评测集污染、样本量与随机性 |
| P11 | 云 GPU 与 Linux 实操 | L17/L18 需要租 GPU、上传数据、后台训练时 | 选卡与租用、SSH、CUDA/PyTorch 自检、文件上传下载、`tmux`/`nohup`、磁盘与断点续训、关机省钱 |

## 两条实战路线

- **路线 A · 先拿到成果：垂域 LoRA 助手**（L01 → L02 → L03 → L04 → L05 → L07 → L08 → L09 → L10 → L16 → L17）
  跳过 L06、L11–L15，先完成「数据 → LoRA → 合并导出 → 服务 → 对比评估」的闭环。之后再补 L06、L11–L15 和路线 B。
- **路线 B · 完整复现：MiniMind-3 Zero**（L01 → … → L16 → L18）
  在租用 GPU 上用 `pretrain_t2t_mini.jsonl` + `sft_t2t_mini.jsonl` 跑通 Pretrain → SFT → 推理评估；有余力再选做 L12/L13 的 DPO/GRPO。L11–L15 不阻塞 Zero 复现，但决定你能否讲清 MiniMind 的全部能力。

## 如何加课 / 调序

- 直接说：**「插入 P07」**、**「L04 这里没懂，先补 attention 直觉」**、**「我想先做垂域助手，跳到 L17 需要什么」**。
- 主线一旦调整，我会先更新 `MISSION.md` / `COURSE.md` / `reference/course-map.html`，再继续写课，避免路线图与真实课程脱节。
