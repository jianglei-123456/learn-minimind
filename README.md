# MiniMind 学习工作区

以 [jingyaogong/minimind](https://github.com/jingyaogong/minimind) 为载体的个人教学仓库：课程页面、追踪实验脚本、课程地图、术语表与学习记录。目标是先跑通再补原理，最终能复现全链路并做出自己的垂域 LoRA 助手。

## 从哪里开始

- **第 1 课**：[lessons/0001-run-minimind-inference.html](lessons/0001-run-minimind-inference.html)
- **第 2 课**：[lessons/0002-tokenizer-and-chat-template.html](lessons/0002-tokenizer-and-chat-template.html)
- **第 3 课（当前进度）**：[lessons/0003-model-skeleton-and-parameter-ledger.html](lessons/0003-model-skeleton-and-parameter-ledger.html)
- **课程地图**：[reference/course-map.html](reference/course-map.html)（文本版：[COURSE.md](COURSE.md)）
- **术语表**：[reference/glossary.html](reference/glossary.html)
- **参数账本速查**：[reference/model-anatomy.html](reference/model-anatomy.html)
- **骨架直觉（零公式）**：[reference/model-intuition.html](reference/model-intuition.html)
- **按需补课 P01**：[lessons/p01-pytorch-minimum.html](lessons/p01-pytorch-minimum.html)（PyTorch 最小实践）
- **按需补课 P02**：[lessons/p02-vectors-and-matrices.html](lessons/p02-vectors-and-matrices.html)（向量、矩阵与线性变换）
- **学习使命与偏好**：[MISSION.md](MISSION.md)、[NOTES.md](NOTES.md)
- **学习记录**：[learning-records/](learning-records/)
- **主源与社区**：[RESOURCES.md](RESOURCES.md)

## 目录

```text
.
├── lessons/             # 主线课程与 P 系列补课，一课一个自包含 HTML
├── labs/                # 课程配套的追踪 / 实验脚本
├── reference/           # 课程地图、术语表等可反复查阅的资料
├── assets/              # 课程共用样式与交互组件（teach.css、quiz.js）
├── learning-records/    # 学习记录
├── COURSE.md            # 主线 18 课 + P01–P11 按需补充池（路线唯一来源）
├── MISSION.md           # 学习使命、成功标准与范围
├── NOTES.md             # 教学偏好、环境备忘、维护约定
├── RESOURCES.md         # 高质量主源与社区
├── requirements.txt     # 可选：与下面安装命令同步的直接依赖清单
└── README.md            # 本文件：环境还原步骤以此为准
```

## 在另一台机器还原可用环境

以下步骤按 README 单独执行即可，不依赖其它环境配置文件。已在 **Windows 11 + PowerShell 7 + Python 3.11.7** 上实际验证；Linux 只需把 `.venv\Scripts\python.exe` 换成 `.venv/bin/python`，macOS 见第 2 步的说明。

**前置条件**：Python 3.11（本工作区用 3.11.7；3.12+ 未验证）、Git、可访问 GitHub / PyPI / ModelScope（或 HuggingFace）的网络、约 1.5–2 GB 磁盘空间。

### 1. 取得本仓库与上游 MiniMind 源码

先进入本仓库根目录（如果你正在另一台机器上，先克隆/复制本仓库）。然后固定上游提交：

```powershell
git clone https://github.com/jingyaogong/minimind.git minimind
git -C minimind checkout 6c774d858ac7069e89c45c9968420438df8d0bb8
```

### 2. 创建虚拟环境并安装依赖

先进入本仓库根目录。`python` 需指向 3.11；如果系统里有多个版本，用 `py -3.11 -m venv .venv`（Windows）或 `python3.11 -m venv .venv`（Linux/macOS）。

**Windows（PowerShell 7，CPU 版，已验证）：**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install "transformers==4.57.6" "datasets==3.6.0" "numpy==1.26.4" "pyarrow==17.0.0" "modelscope==1.40.3" "fastapi==0.120.1" "uvicorn==0.38.0" "pydantic==2.11.5" "openai==1.59.6" "streamlit==1.50.0" "swanlab==0.9.8"
```

**Linux：** 把 `.\.venv\Scripts\python.exe` 全部换成 `.venv/bin/python`，命令其余部分相同（CPU 版 torch 同样走 `--index-url https://download.pytorch.org/whl/cpu`）。

**macOS：** 把 Python 路径换成 `.venv/bin/python`；torch 改用 PyPI 默认 wheel：`.venv/bin/python -m pip install torch==2.6.0`，其余包同上。macOS 上没有 CUDA，本课程的 GPU 训练会在 Linux 云机上做。

**每个包在装什么：**

| 包 | 用途 |
|---|---|
| `torch==2.6.0` | 模型与训练；CPU 版来自 PyTorch CPU 索引 |
| `transformers==4.57.6` | 加载 Transformers 格式的 `minimind-3`、Tokenizer、TextStreamer |
| `datasets==3.6.0` | 以流式 jsonl 方式构造训练数据集 |
| `numpy==1.26.4` | 数值基础；与仓库锁定版本一致 |
| `pyarrow==17.0.0` | `datasets` 的后端；**必须钉住**，新版 pyarrow 要求 NumPy 2，会和 `numpy==1.26.4` 冲突 |
| `modelscope==1.40.3` | 下载 MiniMind-3 模型与后续数据集 |
| `fastapi` / `uvicorn` / `pydantic` | 第 16 课起启动 OpenAI 兼容 API 服务 |
| `openai==1.59.6` | 第 16 课起测试 API / 工具调用 |
| `streamlit==1.50.0` | 可选 WebUI；会要求 `pandas<3`，pip 会自动选 `pandas==2.3.3` |
| `swanlab==0.9.8` | 可选训练曲线记录（`--use_wandb`） |

> `requirements.txt` 是同一份直接依赖清单的便捷写法（不含上面的 torch 安装步骤）。如果它在仓库里，第 2 步的第二条 pip 长命令可以替换为：
> `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`。README 里的逐包命令是完整备份；两者只需选一种。

**云 GPU（后续第 17/18 课）：** 在 Linux GPU 机器上把 torch 的安装换成与你驱动/CUDA 匹配的 wheel，例如：

```bash
.venv/bin/python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
```

其余包与第 2 步完全相同。装完用 `.venv/bin/python -c "import torch; print(torch.cuda.is_available())"` 应输出 `True`。其余步骤（模型下载、验证命令）不变，只把 `.venv\Scripts\python.exe` 换成 `.venv/bin/python`。

### 3. 下载 MiniMind-3 模型

回到仓库根目录，任选其一：

```powershell
# 方式 A：ModelScope（国内推荐）
.\.venv\Scripts\modelscope.exe download --model gongjy/minimind-3 --local_dir .\minimind-3

# 方式 B：HuggingFace（ModelScope 不可用时）
git clone https://huggingface.co/jingyaogong/minimind-3 minimind-3
```

Linux / macOS 下方式 A 改用 `.venv/bin/modelscope download --model gongjy/minimind-3 --local_dir ./minimind-3`。模型约 128 MB，下载后应包含 `config.json`、`model.safetensors`、`tokenizer.json`、`tokenizer_config.json` 等文件。

### 4. 验证环境并跑通第 1 课

在仓库根目录先验证依赖能导入（应输出 `2.6.0+cpu False`；GPU 机器为 `2.6.0+cu124 True`）：

```powershell
.\.venv\Scripts\python.exe -c "import torch, transformers, datasets, fastapi, uvicorn, openai, streamlit, swanlab; print(torch.__version__, torch.cuda.is_available())"
```

再跑追踪脚本（从仓库根目录执行）：

```powershell
.\.venv\Scripts\python.exe labs\lesson01_trace.py
```

看到 `params: 63.91M`、`logits shape: (1, 27, 6400)`、前 5 个候选 token 及其概率，并在最后打印一段通顺的中文回答，就说明环境可用。最后可运行仓库自带推理脚本确认上游能跑：

```powershell
cd minimind
..\.venv\Scripts\python.exe eval_llm.py --load_from ../minimind-3 --device cpu --max_new_tokens 64
cd ..
```

在 `[0] 自动测试 / [1] 手动输入` 后输入 `0` 或 `1` 即可；纯 CPU 上约 25–36 tokens/s。

### 5. 后续训练需要的数据（可选，L08 起才用到）

第 1 课不需要训练数据。做预训练 / SFT 时，到 [MiniMind 数据集页面](https://www.modelscope.cn/datasets/gongjy/minimind_dataset/files) 单独下载 `pretrain_t2t_mini.jsonl` 和 `sft_t2t_mini.jsonl`，放到 `minimind/dataset/` 目录。不需要下载完整数据集。

### 常见问题

- **`ImportError: pyarrow requires NumPy 2.0 or newer`**：`pyarrow` 被装成了新版；重装 `pyarrow==17.0.0`（并保持 `numpy==1.26.4`）。
- **中文输出乱码**：PowerShell 里先执行 `$env:PYTHONUTF8='1'`；`labs/lesson01_trace.py` 自己会重设输出编码。
- **`git clone minimind` 报目录已存在**：说明已克隆过；`git -C minimind checkout 6c774d858ac7069e89c45c9968420438df8d0bb8` 固定提交即可。
- **下载模型很慢**：改用 HuggingFace 方式或手动从 ModelScope 页面下载后放入 `minimind-3/`。

## 不纳入 Git 的内容

| 路径 | 原因 |
|---|---|
| `.venv/`、`venv/` | 本地虚拟环境，按上面的 README 步骤重建 |
| `minimind/` | 上游第三方仓库（含自己的 `.git`），按第 1 步固定提交另行克隆 |
| `minimind-3/`、`*.pth`、`*.safetensors` 等 | 大体积模型 / 训练权重，可重新下载或生成 |
| `out/`、`checkpoints/`、`runs/`、`wandb/` | 训练输出与实验产物 |
| `__pycache__/`、`.pytest_cache/`、`*.log` 等 | 缓存、日志、临时文件 |
| `.env`、`.env.*` | 本地密钥；`.env.example` 可保留 |

完整规则见 [.gitignore](.gitignore)。

## 当前进度

- 主线：**L01–L03 已上线**；L04–L18 待开课。
- 按需依赖课：**P01–P02 已上线**；P03–P11 已规划，尚未落成；卡住时说「插入 Pxx」即可。
- 下一步：完成第 3 课（或补完 P01/P02），然后回复「继续 L04」。
