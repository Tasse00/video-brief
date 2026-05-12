# video_reader.steps

## 模块职责

`video_reader.steps` 保存 Video Reader pipeline 的具体处理步骤。每个步骤只负责自己的输入、输出、覆盖行为和最小校验。

## 对外接口

- `downsample.run(paths, input_video)`：生成 `downsampled.mp4`，并透传 `ffmpeg` 日志。
- `frames.run(paths, frame_interval_seconds)`：生成 `frames/*.jpg`。
- `asr.run(paths, settings)`：生成 `segments.json`，并逐段打印识别进度。
- `chunks.run(paths, chunk_duration_seconds)`：生成 `chunks/*.json`。
- `vlm_understanding.run(paths, settings)`：重置非连续完成的 tail chunk，按顺序调用 VLM 更新 chunk 描述，并打印 chunk 处理进度。
- `summary.run(paths, input_video, settings)`：校验全部 chunk 已处理完成，调用独立总结模型生成 `video_summary.md`。

## 内部结构

- `downsample.py`：调用 ffmpeg 下采样。
- `frames.py`：调用 ffmpeg 抽帧。
- `asr.py`：调用 faster-whisper 生成字幕片段。
- `chunks.py`：读取视频时长并按固定窗口组织 chunk。
- `vlm_understanding.py`：调用远端 VLM 顺序理解 chunk。
- `summary.py`：汇总全部 chunk 内容并调用总结模型生成最终 Markdown 报告。

## 依赖模块

- 依赖 `video_reader.config` 获取运行配置。
- 依赖 `video_reader.models` 读写结构化 JSON 数据。
- 依赖 `video_reader.paths` 定位任务目录产物。
- 依赖 `video_reader.vlm_client` 和 `video_reader.vlm_prompt` 执行 chunk 级 VLM 理解。
- 依赖 `video_reader.summary_prompt` 和 `video_reader.vlm_client` 执行最终 summary 生成。
