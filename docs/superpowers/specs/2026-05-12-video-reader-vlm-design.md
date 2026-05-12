# Video Reader VLM 设计文档

## 背景

当前项目已经具备稳定的文件夹式任务管理和可续跑 pipeline：

```text
downsample -> extract_frames -> asr -> make_chunks -> process_chunks -> summary
```

其中 `process_chunks` 仍然是占位实现，只会把 chunk 标记为已处理并写入一段固定文案。下一步需要在不破坏现有任务目录约定、状态管理方式和 CLI 使用方式的前提下，把这一阶段替换为真实的 VLM 视频理解。

本次设计严格贴合 `docs/draft.md` 的原始规划，不扩展为多 provider 架构，不引入新的全局进度模型，也不改变 `Chunk` 的核心数据结构。

## 目标

为每个 chunk 调用远端 `llama-server` 提供的 OpenAI 风格 `v1/chat/completions` 接口，基于：

- 当前 chunk 的全部图片
- 当前 chunk 的 ASR 片段
- 前若干个已完成 chunk 的理解结果

生成当前 chunk 的 `chunk_description`，并写回对应的 `chunks/*.json` 文件。全部 chunk 处理完成后，现有 `summary` 步骤继续基于全量 `asr_segments` 和全部 `chunk_description` 产出最终报告。

## 非目标

本阶段不实现：

- 多模型 provider 抽象。
- VLM 自动重试、指数退避或复杂容错。
- 将原始 VLM 返回、调试元数据或错误信息持久化到 chunk 文件。
- 在 `process_chunks` 阶段重新筛选、裁剪或采样帧图片。
- 结构化 JSON 输出协议。
- 改造 `summary` 的最终报告结构。

## 设计原则

- 保持现有 pipeline 顺序和 `state.json` 语义不变。
- `process_chunks` 必须按视频顺序理解，不能乱序完成。
- `chunk_description` 重点表达视觉内容，语音只作为辅助上下文。
- `make_chunks` 决定 chunk 用哪些图片，VLM 阶段只消费 `chunk.frames`。
- `state.json` 只维护步骤级状态，chunk 级恢复点继续依赖每个 chunk 文件自身的 `processed` 与 `chunk_description`。
- 第一版优先跑通稳定链路，避免超前抽象。

## 模块改动

### 新增文件

- `video_reader/vlm_client.py`
  - 负责向 `llama-server` 的 `v1/chat/completions` 发起 HTTP 请求。
  - 输入为已经组装好的 OpenAI 风格消息。
  - 输出为模型返回的文本内容。

- `video_reader/vlm_prompt.py`
  - 负责构造 `system` 与 `user` 消息。
  - 负责把本地 jpg 文件读取为 base64，并包装成 `image_url` 的 `data:` URL。

- `video_reader/steps/vlm_understanding.py`
  - 负责顺序遍历 chunk。
  - 负责跳过开头连续已完成的 chunk。
  - 负责从断点开始重建后续连续理解链。
  - 负责调用 prompt builder 与 VLM client。
  - 负责原子写回 chunk 文件。

### 修改文件

- `video_reader/pipeline.py`
  - 将 `placeholder_understanding.run(paths)` 替换为 `vlm_understanding.run(paths, settings)`。

- `video_reader/config.py`
  - 增加 VLM 运行参数读取。

- `.env.example`
  - 增加全部 VLM 环境变量及中文注释。

- `README.md`
  - 补充 `.env.example` 中的 VLM 配置说明。
  - 说明 `process_chunks` 会访问远端 VLM 服务。

- `video_reader/steps/README.md`
  - 将占位理解步骤描述更新为真实 VLM 理解步骤。

### 保持不变

- `video_reader/models.py`
  - 第一版不扩展 `Chunk` 字段。
  - 继续使用 `processed` 和 `chunk_description` 表达本阶段产出。

## 配置设计

新增环境变量：

```env
VLM_BASE_URL=http://127.0.0.1:8080/v1
VLM_MODEL=your-vlm-model
VLM_TIMEOUT_SECONDS=300
VLM_PREVIOUS_CHUNK_COUNT=2
VLM_API_KEY=
```

配置含义：

- `VLM_BASE_URL`
  - 远端 `llama-server` 的 OpenAI 风格 API 基础地址。
  - 代码中通过 `${VLM_BASE_URL}/chat/completions` 调用。

- `VLM_MODEL`
  - 请求中使用的模型名。

- `VLM_TIMEOUT_SECONDS`
  - 单次 `chat/completions` 请求超时秒数。
  - 默认值为 `300`。

- `VLM_PREVIOUS_CHUNK_COUNT`
  - 处理当前 chunk 时，最多向前附带多少个连续前文 chunk 的 `chunk_description`。
  - 用于保持上下文连续性。

- `VLM_API_KEY`
  - 可选配置。
  - 若非空，则以 `Authorization: Bearer <key>` 发送。
  - 若为空，则不发送鉴权头。

## chunk_description 设计

`chunk_description` 的职责不是复述 ASR，而是补足最终 summary 阶段单看字幕无法稳定得到的视觉信息。最终 `summary` 已经能看到所有 chunk 的 ASR，因此本阶段必须把重点放在“这一段画面里看到了什么”。

固定输出为半结构化中文文本：

```text
画面主体:
- ...

关键视觉事件:
- ...

画面文字与界面:
- ...

与语音关系:
- ...

上下文衔接:
- ...
```

输出约束：

- 重点描述人物、场景、镜头、界面、物体、操作和状态变化。
- 只在必要时说明画面与语音的对应关系。
- 不大段复述 ASR 原文。
- 不输出 JSON。
- 不在格式之外增加解释性前后缀。

## 请求消息设计

### system message

`system` message 只放稳定规则，不包含具体视频数据。职责：

- 定义模型角色为视频理解助手。
- 明确任务是为“当前 chunk”生成 `chunk_description`。
- 要求重点观察画面，不重复字幕。
- 要求输出严格遵循半结构化文本格式。

### user message

`user` message 采用 OpenAI 风格多模态 content 数组，包含一段文本和当前 chunk 的全部图片。

文本部分固定包含三段信息：

1. 前文上下文
   - 最多包含 `VLM_PREVIOUS_CHUNK_COUNT` 个连续前文 chunk。
   - 只附带它们的 `chunk_description`，不重复附带它们的 ASR。

2. 当前处理目标
   - 当前 chunk 编号。
   - 当前 chunk 时间范围。
   - 当前 chunk 的 ASR 片段列表。

3. 明确指令
   - 基于下方图片和上下文生成当前 chunk 的理解结果。
   - 重点描述视觉信息，不要复述字幕原文。

图片部分：

- 按 `chunk.frames` 的顺序全部附带。
- 每张图片从任务目录 `frames/` 读取本地 jpg 文件。
- 组装为 `data:image/jpeg;base64,...`。

消息结构示意：

```json
[
  {
    "role": "system",
    "content": "..."
  },
  {
    "role": "user",
    "content": [
      {
        "type": "text",
        "text": "..."
      },
      {
        "type": "image_url",
        "image_url": {
          "url": "data:image/jpeg;base64,..."
        }
      }
    ]
  }
]
```

## process_chunks 顺序处理语义

`process_chunks` 必须按视频顺序理解，不能跳过断点后的 chunk，也不能信任断点后“看起来已完成”的旧结果。

处理规则：

1. 按 chunk 文件名顺序读取所有 `chunks/*.json`。
2. 在真正开始处理前，先从头扫描一次 chunk 状态，识别“开头连续已完成 chunk”的最长前缀。
3. 一旦遇到第一个未完成 chunk，则该位置之后的所有 chunk 都不再视为可信完成结果。
4. 对于不属于这段“连续已完成前缀”的 chunk，无论原先是否写着 `processed=true` 或已有 `chunk_description`，都要先统一重置为未完成状态：
   - `processed = false`
   - `chunk_description = null`
5. 状态重置完成后，前面连续已完成的 chunk 可以跳过；从第一个未完成 chunk 开始到结尾，按顺序重新处理。

这样可以保证：

- 当前 chunk 的理解永远建立在连续前文之上。
- 续跑时不会产生断裂的上下文链。
- 即使出现人工修改或历史遗留的“后面已完成、前面未完成”状态，也会在每次步骤启动时先被清洗成一致状态。

## vlm_understanding 处理流程

`vlm_understanding.run(paths, settings)` 的处理步骤：

1. 读取并排序所有 chunk 文件。
2. 若没有 chunk 文件，抛出异常。
3. 从头扫描，识别开头连续已完成 chunk 的最长前缀。
4. 将不属于该前缀的所有 chunk 统一重置为未完成状态，并原子写回文件。
5. 对于该前缀中的 chunk，打印跳过日志。
6. 从前缀结束后的第一个 chunk 开始，按顺序逐个处理直到末尾：
   - 读取当前 chunk。
   - 收集它前面最多 `VLM_PREVIOUS_CHUNK_COUNT` 个连续已完成 chunk 的 `chunk_description`。
   - 读取当前 chunk 的 `asr_segments`。
   - 根据 `chunk.frames` 读取全部图片。
   - 调用 `vlm_prompt` 组装消息。
   - 调用 `vlm_client` 请求远端 VLM。
   - 将返回文本写回当前 chunk：
     - `processed = true`
     - `chunk_description = <model output>`
   - 通过临时文件原子替换更新 chunk 文件。
7. 若任一 chunk 处理失败，立即抛出异常并终止步骤。

日志风格保持现有 pipeline 风格，例如：

```text
[process_chunks] 跳过已完成 chunk 1/10: 000001
[process_chunks] 处理 chunk 2/10: 000002
```

## 错误处理

第一版错误处理保持简单直接：

- HTTP 非 2xx：视为当前 chunk 失败。
- 请求超时：视为当前 chunk 失败。
- 响应体缺少可提取文本：视为当前 chunk 失败。
- 当前 chunk 处理失败后，立即终止整个 `process_chunks` 步骤。

由 `Pipeline` 统一负责：

- 打印步骤失败日志。
- 将 `state.json` 标记为 `stopped`。
- 记录 `process_chunks failed: ...` 一类错误原因。

本阶段不做：

- 自动重试。
- 部分容错后继续处理后续 chunk。
- 将错误详情写入 chunk 文件。

## 对现有 summary 的影响

本次设计不要求改造 `summary` 的总体结构。现有 `summary` 仍然负责：

- 校验所有 chunk 都已经处理完成。
- 汇总每个 chunk 的时间范围和 `chunk_description`。
- 生成 `video_summary.md`。

最终 summary 阶段可以继续消费所有 chunk 中已有的 `asr_segments` 和 `chunk_description`。因此 `process_chunks` 只需要专注于补充视觉理解，不需要在本阶段承担完整总结职责。

## 测试设计

需要新增或调整的测试范围：

### 配置测试

- 能正确读取 `VLM_BASE_URL`。
- 能正确读取 `VLM_MODEL`。
- `VLM_TIMEOUT_SECONDS` 默认值为 `300`。
- 能正确读取 `VLM_PREVIOUS_CHUNK_COUNT`。

### prompt 测试

- 能生成固定的 `system` message。
- `user` message 文本中包含前文 chunk 理解、当前 chunk 时间范围和 ASR。
- 能把 jpg 编码为 `data:image/jpeg;base64,...`。
- 图片顺序与 `chunk.frames` 一致。

### client 测试

- 成功响应时能正确提取文本。
- 非 2xx 响应时抛出明确异常。
- 超时异常时抛出明确异常。
- 响应缺少文本内容时抛出明确异常。

### step 测试

- 单个未处理 chunk 成功后会写回 `processed=true` 和 `chunk_description`。
- 开头连续已完成 chunk 会被跳过。
- 断点之后即使原来标记已完成，也会被重新处理并覆盖。
- 某个 chunk 失败时立即停止，后续 chunk 不处理。
- 无 chunk 文件时抛出异常。

### pipeline 接线测试

- `pipeline.default_steps()` 已从占位理解切换到真实 `vlm_understanding.run(...)`。

## 实现顺序建议

1. 扩展 `Settings` 与 `.env.example`。
2. 编写 `vlm_prompt.py`。
3. 编写 `vlm_client.py`。
4. 编写 `video_reader/steps/vlm_understanding.py` 并替换 pipeline 接线。
5. 更新相关测试。
6. 最后更新 README 和步骤文档。

## 风险与取舍

- 直接发送 base64 图片会增大请求体，但能显著简化部署与调用链路，这对第一版是合理取舍。
- 不做自动重试意味着偶发网络失败会直接中断步骤，但能保持状态语义简单可预测。
- 不扩展 chunk schema 意味着调试信息较少，但能避免当前阶段过度设计。

第一版的优先级是跑通“本地任务目录 -> 顺序 VLM 理解 -> 断点续跑 -> 最终总结”这条主链路，而不是提前建设通用化抽象。
