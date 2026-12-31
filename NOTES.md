# NOTES

## 教学偏好（2026-12-30 确认）

- 目标：全链路复现 + 垂域应用实操并重（「1+3，实操为主」）。
- 节奏：先跑通可运行结果，再补原理；不先讲一大套数学。
- 算力：没有本地 NVIDIA GPU，可以租云 GPU；能用 CPU 验证的推理/小实验先在 CPU 完成。
- 课程拆分：按完整能力单元切分，不按单个文件/函数切碎，不考虑学习时长。
- 依赖课：用户会在学习过程中随时要求插入前置课（P 系列）；插入后要回到主线。
- 语言：中文；术语第一次出现时中英对照，之后严格遵循 `reference/glossary.html`。
- 原理讲解偏好（2026-12-31 确认）：用户认可「先抛开公式，讲清每个部件为什么存在、在算法里担什么角色」的直觉讲法；复杂结构先给整体工作画面与比喻，再进入形状和公式。已整理为 `reference/model-intuition.html`。

## 工作区约定

- 主线课程：`lessons/NNNN-*.html`，编号即顺序；不要跳号，新课编号取最大值 + 1。
- 路线图：`COURSE.md` 是文本版唯一来源；修改路线时同步更新 `reference/course-map.html`。
- 术语：新增术语先写入 `reference/glossary.html`，之后课程只用该写法。
- 依赖池：P01–P11 是「按需插入」的短课，不默认全写；只有当用户卡住或主动要求时才落成 `lessons/` 配套材料。P 系列命名 `lessons/pNN-<slug>.html`，配套实验 `labs/pNN_<slug>.py`；页面要有「回到插入点」链接与顶部 PNN 标记。当前 P01–P02 已上线，其余待按需。
- 学习记录：只有用户展示出真实理解或更正误解后才新增 `learning-records/`，不记录「已看过」。
- 每课主源：优先用仓库代码 + 原始论文/权威课程；外部链接放在 `RESOURCES.md`。
- 参考文档：除 `course-map.html`、`glossary.html` 外，速查卡与直觉类参考也放 `reference/<slug>.html`（当前有 `model-anatomy.html`、`model-intuition.html`），相关课程页与参考页互相链接。
- 课程代码框：所有命令/代码块统一用 `.code` 组件（`.code-head` + `<pre><code>`），页面底部必须同时引入 `../assets/quiz.js` 与 `../assets/code-copy.js`，复制按钮由脚本自动添加到右上角，不要在页面里手写按钮或裸 `<pre>`。`.output` 是终端输出展示，不加复制按钮。
- 离堂回忆：每个 `离堂回忆` 小节都要在问题下面配一个 `<details><summary>展开参考答案（先自己答一遍）</summary>…</details>`，答案默认遮住，覆盖主问题与小问题；`.recall details` 已有暗色样式。
- 环境还原：以 `README.md` 的「在另一台机器还原可用环境」为准；`requirements.txt` 只是同一份直接依赖的便捷写法，任何依赖变更必须同步改 README 与 `requirements.txt`，并尽量在全新虚拟环境验证。

## 本机环境备忘（已实测）

- 系统：Windows 11 + PowerShell 7；主工作目录 `E:\Dev\jianglei\learn-minimind`。
- 仓库：`minimind/`，`git clone --depth 1`，提交 `6c774d8`（2026-12-17）。
- 模型：`minimind-3/`，通过 `modelscope download --model gongjy/minimind-3 --local_dir ./minimind-3` 下载，约 128 MB。
- 虚拟环境：`.venv/`（Python 3.11.7）
  - 核心：`torch==2.6.0+cpu`、`transformers==4.57.6`、`datasets==3.6.0`、`numpy==1.26.4`、`modelscope==1.40.3`、`tokenizers==0.22.2`
  - 后续课所需：`fastapi==0.120.1`、`uvicorn==0.38.0`、`pydantic==2.11.5`、`openai==1.59.6`、`streamlit==1.50.0`、`swanlab==0.9.8`（Streamlit 使 pandas 解析为 `2.3.3`）
  - **注意**：`pyarrow` 必须钉在 `17.0.0`；新版 pyarrow 要求 NumPy 2，会和仓库钉住的 1.26.4 冲突。
  - 还原验证：2026-12-30 用 README 的 Windows CPU 命令新建临时 venv 完整安装，`pip check` 通过，`labs/lesson01_trace.py` 可正常生成（约 29 tokens/s）。
- 推理实测：CPU 上 `eval_llm.py` 与 `labs/lesson01_trace.py` 都能跑，约 25–36 tokens/s；无需 GPU 即可上第 1 课。
- 运行前如遇中文乱码，设置 `$env:PYTHONUTF8='1'`；lab 脚本已自行重设 stdout 编码。
- 模型文件 `config.json` 是 Qwen3 兼容结构（`Qwen3ForCausalLM`），`trust_remote_code=True` 加载；本地原生代码在 `minimind/model/model_minimind.py`，两者参数结构对应。
