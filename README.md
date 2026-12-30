# MiniMind 学习工作区

以 [jingyaogong/minimind](https://github.com/jingyaogong/minimind) 为载体的个人教学仓库：课程页面、追踪实验脚本、课程地图、术语表与学习记录。目标是先跑通再补原理，最终能复现全链路并做出自己的垂域 LoRA 助手。

## 从哪里开始

- **第 1 课（当前进度）**：[lessons/0001-run-minimind-inference.html](lessons/0001-run-minimind-inference.html)
- **课程地图**：[reference/course-map.html](reference/course-map.html)（文本版：[COURSE.md](COURSE.md)）
- **术语表**：[reference/glossary.html](reference/glossary.html)
- **学习使命与偏好**：[MISSION.md](MISSION.md)、[NOTES.md](NOTES.md)
- **学习记录**：[learning-records/](learning-records/)
- **主源与社区**：[RESOURCES.md](RESOURCES.md)

## 目录

```text
.
├── lessons/             # 主线课程，一课一个自包含 HTML
├── labs/                # 课程配套的追踪 / 实验脚本
├── reference/           # 课程地图、术语表等可反复查阅的资料
├── assets/              # 课程共用样式与交互组件（teach.css、quiz.js）
├── learning-records/    # 学习记录
├── COURSE.md            # 主线 18 课 + P01–P11 按需补充池（路线唯一来源）
├── MISSION.md           # 学习使命、成功标准与范围
├── NOTES.md             # 教学偏好、环境备忘、维护约定
├── RESOURCES.md         # 高质量主源与社区
└── requirements.txt     # 直接 Python 依赖（不含虚拟环境）
```

## 本地环境

当前机器已经准备好 `.venv/`、`minimind/` 和 `minimind-3/`，可直接运行第 1 课。仓库不跟踪这三项内容；如果是重新克隆本仓库，按下面步骤恢复环境（Windows + PowerShell 7）：

### 1. 准备上游 MiniMind 源码（固定提交）

```powershell
git clone https://github.com/jingyaogong/minimind.git minimind
git -C minimind checkout 6c774d858ac7069e89c45c9968420438df8d0bb8
```

### 2. 创建虚拟环境并安装依赖

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`pyarrow==17.0.0` 必须钉住：更新版 pyarrow 要求 NumPy 2，而仓库锁定 `numpy==1.26.4`。

### 3. 下载 MiniMind-3 模型

```powershell
.\.venv\Scripts\modelscope.exe download --model gongjy/minimind-3 --local_dir .\minimind-3
```

### 4. 跑通第 1 课

```powershell
cd minimind
..\.venv\Scripts\python.exe eval_llm.py --load_from ../minimind-3 --device cpu --max_new_tokens 64
cd ..
.\.venv\Scripts\python.exe labs\lesson01_trace.py
```

Linux / macOS 把 `.venv\Scripts\python.exe` 换成 `.venv/bin/python` 即可。纯 CPU 上推理约 25–36 tokens/s，第 1 课无需 GPU。

## 不纳入 Git 的内容

| 路径 | 原因 |
|---|---|
| `.venv/`、`venv/` | 本地虚拟环境，可由 `requirements.txt` 重建 |
| `minimind/` | 上游第三方仓库（含自己的 `.git`），按上面的固定提交另行克隆 |
| `minimind-3/`、`*.pth`、`*.safetensors` 等 | 大体积模型 / 训练权重，可重新下载或生成 |
| `out/`、`checkpoints/`、`runs/`、`wandb/` | 训练输出与实验产物 |
| `__pycache__/`、`.pytest_cache/`、`*.log` 等 | 缓存、日志、临时文件 |
| `.env`、`.env.*` | 本地密钥；`.env.example` 可保留 |

规则见 [.gitignore](.gitignore)。

## 当前进度

- 主线：**L01 已上线**；L02–L18 待开课。
- 按需依赖课：P01–P11 已规划，尚未落成；卡住时说「插入 Pxx」即可。
- 下一步：完成第 1 课，然后回复「继续 L02」。
