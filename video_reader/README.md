# video_reader

## 模块职责

`video_reader` 是 Video Reader 的核心 Python 包，负责 CLI 入口、运行配置、任务状态模型、任务目录路径、状态持久化、VLM 请求封装、summary prompt 构造和固定顺序 pipeline 调度。

## 对外接口

- `video_reader.cli:app`：Typer 应用对象。
- `video_reader.cli:main`：console script 入口。
- `video_reader.pipeline.Pipeline`：按 `state.json` 续跑任务，并打印步骤开始/完成日志。
- `video_reader.state_store.StateStore`：读取和更新任务状态。

## 内部结构

- `cli.py`：命令行入口。
- `config.py`：环境变量配置。
- `models.py`：持久化数据模型。
- `paths.py`：任务目录路径。
- `state_store.py`：状态文件读写和状态转换。
- `pipeline.py`：固定步骤调度。
- `summary_prompt.py`：构造最终 summary 的文本消息。
- `vlm_prompt.py`：构造 VLM 多模态消息。
- `vlm_client.py`：发送 OpenAI 风格聊天补全请求，供 chunk 理解和 summary 复用。
- `steps/`：具体处理步骤。

## 依赖模块

- 依赖 `video_reader.steps` 执行具体视频处理步骤。
