# Video Reader MVP 设计文档

## 背景

Video Reader 是一个 Python CLI 工具，用于把一个本地视频处理成可阅读的理解报告。第一版目标不是立即打磨大模型理解效果，而是先建立稳定、可续跑、可观察的任务框架。

用户通过显式任务目录管理一次视频理解任务。任务目录保存输入引用、处理中间产物、进度状态和最终报告。CLI 只根据 `state.json` 判断进度，不根据已存在产物自动修复状态。

## MVP 范围

本阶段实现：

- 显式任务目录工作流：`init`、`run`、`status`、`report`。
- `state.json` 作为唯一进度事实来源。
- 连续执行 pipeline：`run` 从第一个未完成步骤开始，一路执行到结束。
- 每个步骤成功后立即持久化状态。
- 真实本地处理：ffmpeg 下采样、抽帧、faster-whisper ASR、固定时间窗口 chunk。
- 占位理解：chunk description 写入明确占位文案，summary 基于占位内容生成 Markdown。
- 根目录维护 `.env.example`，列出全部环境变量默认值，并用中文注释说明每个变量的用途、可选值或单位。

本阶段不实现：

- `reset`、`--from`、指定步骤重跑。
- 根据已有产物自动修复 `state.json`。
- 真实 VLM 调用、prompt 优化、模型重试策略。
- 插件式 step graph 或动态 pipeline。
- 默认测试中的真实 ffmpeg / faster-whisper 慢速集成测试。

## CLI 设计

第一版采用显式任务目录：

```bash
video-reader init /path/to/input.mp4 -o understand-video-260511171040
video-reader status understand-video-260511171040
video-reader run understand-video-260511171040
video-reader report understand-video-260511171040
```

命令职责：

- `init`：校验输入视频存在，创建任务目录和初始 `state.json`。不做视频处理。若任务目录已存在且非空，失败。
- `run`：读取 `state.json`，从第一个 `false` step 开始连续执行，直到失败或全部完成。
- `status`：只读取 `state.json`，展示当前状态、当前步骤、下一个未完成步骤和所有 step 完成情况。
- `report`：读取并打印 `video_summary.md`。如果 summary 未完成或报告不存在，提示尚未生成报告。

## 任务目录结构

```text
task_dir/
  state.json
  downsampled.mp4
  segments.json
  frames/
    000000000.jpg
  chunks/
    000001.json
  video_summary.md
```

约定：

- `state.json` 是唯一进度事实来源。
- JSON、Markdown 等单文件产物使用临时文件原子替换。
- 目录产物由对应步骤负责管理。步骤重跑时可以清理自己的输出目录，保证覆盖行为一致。
- `frames/` 使用毫秒时间戳命名图片，如 `000000000.jpg`、`000005000.jpg`。
- `chunks/` 使用 1-based 固定位宽序号命名，如 `000001.json`。

## 状态模型

初始 `state.json`：

```json
{
  "input_video": "/path/to/input.mp4",
  "status": "pending",
  "created_at": "2026-05-11T17:10:40+08:00",
  "updated_at": "2026-05-11T17:10:40+08:00",
  "current_step": null,
  "stop_reason": null,
  "steps": {
    "downsample": false,
    "extract_frames": false,
    "asr": false,
    "make_chunks": false,
    "process_chunks": false,
    "summary": false
  }
}
```

状态含义：

- `pending`：任务已初始化，尚未全部完成。
- `processing`：`run` 正在执行某一步。
- `stopped`：步骤失败或被中断，`stop_reason` 记录原因。
- `finished`：所有步骤完成。
- `current_step`：执行中记录当前步骤；失败时保留失败步骤；完成后清空。

Step 顺序固定：

```text
downsample -> extract_frames -> asr -> make_chunks -> process_chunks -> summary
```

`run` 不检查已有产物来修复状态。如果某一步在 `state.json` 中是 `false`，该步骤就会执行并覆盖自己的产物。

## 模块划分

代码包建议为：

```text
video_reader/
  __init__.py
  cli.py
  config.py
  models.py
  paths.py
  state_store.py
  pipeline.py
  steps/
    __init__.py
    downsample.py
    frames.py
    asr.py
    chunks.py
    placeholder_understanding.py
    summary.py
```

职责：

- `cli.py`：Typer 命令入口，只解析参数、调用应用逻辑、格式化输出。
- `config.py`：使用 `pydantic-settings` 读取 `.env` 配置。
- `models.py`：定义 `State`、`Chunk`、`AsrSegment` 等 Pydantic 模型。
- `paths.py`：集中管理任务目录内的路径。
- `state_store.py`：负责 `state.json` 读取、原子写入和状态更新。
- `pipeline.py`：固定 step 顺序调度，处理成功、失败和中断后的状态写入。
- `steps/*`：每个步骤只负责自己的输入、输出和最小产物校验。

新增模块目录时同步维护：

- `video_reader/README.md`：说明包整体职责、对外接口、内部结构、依赖模块。
- `video_reader/steps/README.md`：说明每个步骤的输入、输出和依赖关系。

所有生产 `.py` 文件顶部按项目规则写英文文件注释，并仅列出项目内依赖。

## 配置设计

`.env` 由 `pydantic-settings` 读取。第一版配置集中在本地视频处理和 ASR。所有环境变量必须同步维护在根目录 `.env.example` 中，并且每个变量前必须有中文注释说明用途、推荐值、可选值或单位。

`.env.example` 内容：

```env
# faster-whisper 模型名称。可选值包括 tiny、base、small、medium、large-v3；默认使用 large-v3 以优先保证识别质量。
MODEL_NAME=large-v3

# faster-whisper 推理设备。CPU 环境使用 cpu；NVIDIA GPU 环境可使用 cuda。
DEVICE=cpu

# faster-whisper 计算精度。Apple Silicon / CPU 推荐 int8；NVIDIA GPU 推荐 float16。
COMPUTE_TYPE=int8

# 抽帧间隔，单位为秒。默认每 5 秒抽取 1 帧。
FRAME_INTERVAL_SECONDS=5

# Chunk 固定时间窗口长度，单位为秒。默认每 120 秒生成一个 chunk。
CHUNK_DURATION_SECONDS=120
```

语言不配置，faster-whisper 自动检测。

ffmpeg 下采样默认参考：

```bash
ffmpeg -i "${INPUT}" \
  -vf "select='gt(scene,0.2)+not(mod(n,24))',scale=1280:-2" \
  -c:v libx264 -crf 28 -preset fast \
  -c:a aac -b:a 96k \
  -map 0:v:0 -map 0:a:0 \
  "${OUTPUT_FILE}"
```

默认参数可先写入配置模型，CLI 第一版不暴露细粒度覆盖参数。

## 步骤数据流

### downsample

- 输入：`state.input_video`
- 输出：`downsampled.mp4`
- 实现：调用 ffmpeg 执行下采样和压缩。
- 校验：输出文件存在且非空。

### extract_frames

- 输入：`downsampled.mp4`
- 输出：`frames/*.jpg`
- 实现：按 `FRAME_INTERVAL_SECONDS` 抽帧。
- 命名：毫秒时间戳，例如 `000005000.jpg` 表示 5 秒位置。
- 校验：`frames/` 下至少有一张 jpg。

### asr

- 输入：`downsampled.mp4`
- 输出：`segments.json`
- 实现：faster-whisper，语言自动检测。
- 格式：

```json
[
  {"start": 0.0, "end": 1.25, "text": "..."}
]
```

时间单位统一为秒。允许空数组，以兼容无音频或无人声视频。

### make_chunks

- 输入：`downsampled.mp4`、`frames/*.jpg`、`segments.json`
- 输出：`chunks/000001.json` 等
- 实现：先从 `downsampled.mp4` 读取完整视频时长等元信息，再按 `CHUNK_DURATION_SECONDS` 固定窗口切分，默认 120 秒。
- 切分范围必须覆盖完整视频时长。即使最后一个窗口内没有帧或字幕，也要生成对应 chunk。
- 格式：

```json
{
  "idx": 1,
  "ts_start": "00:00:00",
  "ts_end": "00:02:00",
  "frames": ["000000000.jpg", "000005000.jpg"],
  "asr_segments": [
    {"start": 0.0, "end": 1.25, "text": "..."}
  ],
  "processed": false,
  "chunk_description": null
}
```

校验：至少生成一个 chunk，且 chunk 时间范围覆盖完整视频时长。

### process_chunks

- 输入：`chunks/*.json`
- 输出：更新每个 chunk 文件。
- 第一版不接 VLM，写入：

```text
未接入 VLM，本段包含 N 帧、M 条字幕。
```

并将 `processed` 改为 `true`。

校验：所有 chunk 的 `processed=true` 且 `chunk_description` 非空。

### summary

- 输入：所有 chunk。
- 输出：`video_summary.md`。
- 第一版生成 Markdown 报告，包含输入视频、chunk 数量、每个 chunk 的时间范围和占位描述。
- 校验：报告文件存在且非空。

## 错误处理

`run` 开始某一步前：

- 写入 `status="processing"`。
- 写入 `current_step="<step>"`。
- 更新 `updated_at`。

步骤成功后：

- 写入 `steps[step]=true`。
- 更新 `updated_at`。
- 若还有后续步骤，继续执行。
- 若所有步骤完成，写入 `status="finished"` 并清空 `current_step`。

步骤失败或被中断后：

- 写入 `status="stopped"`。
- 保留 `current_step`。
- 写入简短 `stop_reason`，例如 `downsample failed: ffmpeg exited with code 1`。
- 已完成步骤不回滚。
- 失败步骤保持 `false`。

下一次 `run` 从第一个 `false` step 继续。由于 `state.json` 是唯一事实来源，失败步骤会重跑并覆盖自己的产物。

如果读取到 `status="processing"`，第一版允许继续执行，但提示上次可能异常退出，并按 `state.json` 续跑。不引入锁文件。

## 测试策略

单元测试：

- `state_store`：原子读写、step 更新、失败状态写入。
- `paths`：任务目录路径生成。
- `models`：JSON 序列化和反序列化。
- `chunks`：固定时间窗口分组逻辑。
- `placeholder_understanding`：写入 `processed` 和占位 description。
- `summary`：生成预期 Markdown。

CLI 测试：

- `init` 创建目录和 `state.json`。
- `status` 输出当前状态。
- `report` 在未完成时给出明确提示。

集成测试：

- 使用 mock step runner 验证 `pipeline.run` 按顺序执行。
- 验证每个 step 成功后立即持久化。
- 验证步骤失败时写入 `stopped`、保留 `current_step`、不标记失败 step。

默认测试不运行真实 ffmpeg 和 faster-whisper，避免依赖本机媒体环境和大模型下载。后续可增加手动 smoke test。

## 后续扩展方向

完成 MVP 后，优先扩展：

- 接入真实 VLM chunk 理解。
- 增加 chunk prompt 构造和滑动窗口上下文。
- 增加 summary 大模型生成。
- 增加 `reset task_dir --from STEP`，用于安全重跑某一步及下游步骤。
- 增加更严格的产物校验和可选修复命令。
