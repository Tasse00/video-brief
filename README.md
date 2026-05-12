# Video Reader

Video Reader 是一个 Python CLI 工具，用于把本地视频处理成可阅读的视频理解报告。任务目录保存 `state.json`、中间产物、处理进度和最终报告；`process_chunks` 步骤会调用远端 `llama-server` 提供的 OpenAI 风格 VLM API，对每个 chunk 生成视频内容理解。

## 快速开始

准备环境变量：

```bash
cp .env.example .env
```

至少确认以下模型配置：

```bash
VLM_BASE_URL=http://127.0.0.1:8080/v1
VLM_MODEL=qwen2.5-vl
VLM_TIMEOUT_SECONDS=300
VLM_PREVIOUS_CHUNK_COUNT=2
SUMMARY_BASE_URL=http://127.0.0.1:8080/v1
SUMMARY_MODEL=gpt-4.1-mini
SUMMARY_TIMEOUT_SECONDS=300
```

创建任务：

```bash
video-reader init /path/to/input.mp4 -o understand-video-260511171040
```

运行处理：

```bash
video-reader run understand-video-260511171040
```

`run` 会在标准输出中实时打印当前步骤；其中 `downsample` 会直接透传 `ffmpeg` 日志，`asr` 会逐段打印识别进度，`process_chunks` 会按顺序打印跳过和处理的 chunk，`summary` 会调用独立配置的总结模型生成最终报告。

查看报告：

```bash
video-reader report understand-video-260511171040
```

## 任务目录

```text
task_dir/
  state.json
  downsampled.mp4
  segments.json
  frames/
  chunks/
  video_summary.md
```

`state.json` 是唯一进度事实来源。`run` 会根据状态继续未完成步骤；`process_chunks` 会在重新执行时重置非连续完成的 tail chunk，并重新调用远端 VLM 生成 chunk 描述。

`process_chunks` 会访问远端 VLM 服务生成 chunk 理解；`summary` 会访问独立配置的总结模型，把所有 chunk 的 ASR 和内容理解整合为最终 Markdown 报告。

## 模块列表

| 模块 | 职责 |
| --- | --- |
| `video_reader` | CLI、配置、状态模型、任务路径、VLM 调用、状态持久化和 pipeline 调度 |
| `video_reader.steps` | 下采样、抽帧、ASR、chunk 生成、VLM 理解和报告生成步骤 |
