# Video Reader

Video Reader 是一个 Python CLI 工具，用于把本地视频处理成可阅读的视频理解报告。第一版采用显式任务目录保存 `state.json`、中间产物、处理进度和最终报告，支持失败后按状态继续执行。

## 快速开始

准备环境变量：

```bash
cp .env.example .env
```

创建任务：

```bash
video-reader init /path/to/input.mp4 -o understand-video-260511171040
```

查看状态：

```bash
video-reader status understand-video-260511171040
```

运行处理：

```bash
video-reader run understand-video-260511171040
```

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

`state.json` 是唯一进度事实来源。`run` 不根据已有产物自动修复状态；如果某一步是未完成状态，就执行该步骤并覆盖自己的产物。

## 模块列表

| 模块 | 职责 |
| --- | --- |
| `video_reader` | CLI、配置、状态模型、任务路径、状态持久化和 pipeline 调度 |
| `video_reader.steps` | 下采样、抽帧、ASR、chunk 生成、占位理解和报告生成步骤 |
