# video_reader.steps

## 模块职责

`video_reader.steps` 保存 Video Reader pipeline 的具体处理步骤。每个步骤只负责自己的输入、输出、覆盖行为和最小校验。

## 对外接口

- `downsample.run(paths, input_video)`：生成 `downsampled.mp4`。
- `frames.run(paths, frame_interval_seconds)`：生成 `frames/*.jpg`。
- `asr.run(paths, settings)`：生成 `segments.json`。
- `chunks.run(paths, chunk_duration_seconds)`：生成 `chunks/*.json`。
- `placeholder_understanding.run(paths)`：更新 chunk 的占位描述。
- `summary.run(paths, input_video)`：生成 `video_summary.md`。

## 内部结构

- `downsample.py`：调用 ffmpeg 下采样。
- `frames.py`：调用 ffmpeg 抽帧。
- `asr.py`：调用 faster-whisper 生成字幕片段。
- `chunks.py`：读取视频时长并按固定窗口组织 chunk。
- `placeholder_understanding.py`：写入透明占位理解结果。
- `summary.py`：汇总 chunk 生成 Markdown 报告。

## 依赖模块

- 依赖 `video_reader.config` 获取运行配置。
- 依赖 `video_reader.models` 读写结构化 JSON 数据。
- 依赖 `video_reader.paths` 定位任务目录产物。
