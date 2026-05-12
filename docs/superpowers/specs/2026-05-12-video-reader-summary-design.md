# Video Reader Summary 设计文档

## 背景

当前项目已经具备完整的任务目录式视频理解流程：

```text
downsample -> extract_frames -> asr -> make_chunks -> process_chunks -> summary
```

其中：

- `process_chunks` 已负责顺序处理所有 chunk，并为每个 chunk 写入 `chunk_description`。
- `summary` 目前仍是占位实现，只是把所有 chunk 的时间范围和描述直接拼接成 Markdown。

这导致最终产物还不是一个真正可读的视频内容总结。用户已经明确本工具的目标是“帮我理解视频内容”，因此最终报告应该聚焦视频讲了什么，而不是显式区分画面来源、语音来源或处理细节。

## 目标

在不改变现有 pipeline 顺序、任务目录结构和续跑语义的前提下，将 `summary` 步骤改造成真正的 LLM 总结步骤：

- 读取全部已完成 chunk。
- 以 chunk 为单位组织总结输入。
- 每个 chunk 同时提供：
  - 时间范围
  - ASR 文本
  - `chunk_description`
- 调用独立配置的 OpenAI 风格聊天补全接口。
- 输出面向“视频内容理解”的最终 Markdown 报告 `video_summary.md`。

## 非目标

本阶段不实现：

- 多轮 summary 链路，例如“先压缩再总结”的两阶段总结。
- 章节级中间产物持久化。
- 基于 token 长度的复杂自动裁剪策略。
- 让 summary 模型读取原始图片。
- 在最终报告中显式区分“画面信息”“语音信息”“来源依据”。
- 改造 `process_chunks` 的处理逻辑或 chunk 文件结构。

## 设计原则

- 最终报告只关注“视频内容是什么”。
- `summary` 与 `process_chunks` 使用独立模型配置，互不耦合。
- 复用现有 OpenAI 风格请求能力，不重复建设新的 HTTP 调用层。
- 输入按 chunk 组织，保留时序连续性，但输出不机械按 chunk 展开。
- 最终报告应该先支持快速浏览，再支持按章节深入阅读。
- 保持现有步骤级状态模型不变，成功与失败继续由 `state.json` 表达。

## 用户确认的内容边界

用户已确认：

- `summary` 使用 OpenAI 风格接口，但 provider、model、api key 要和 `process_chunks` 区分开。
- 最终报告采用“总体摘要 + 分章节内容”的组织方式。
- 报告不需要显式说明“画面层面看到了什么”。
- 报告不需要在章节中区分“关键画面与事件”“语音要点”等来源类型。
- summary 的输入按 chunk 组织，每个 chunk 要同时包含 ASR 和 `chunk_description`。

## 配置设计

新增独立的 summary 配置：

```env
SUMMARY_BASE_URL=http://127.0.0.1:8080/v1
SUMMARY_MODEL=your-summary-model
SUMMARY_TIMEOUT_SECONDS=300
SUMMARY_API_KEY=
```

配置含义：

- `SUMMARY_BASE_URL`
  - summary 模型服务的 OpenAI 风格 API 基础地址。
  - 请求路径仍为 `${SUMMARY_BASE_URL}/chat/completions`。

- `SUMMARY_MODEL`
  - summary 请求使用的模型名。

- `SUMMARY_TIMEOUT_SECONDS`
  - 单次 summary 请求超时秒数。
  - 默认值为 `300`。

- `SUMMARY_API_KEY`
  - 可选配置。
  - 若非空，则以 `Authorization: Bearer <key>` 发送。
  - 若为空，则不发送鉴权头。

说明：

- `SUMMARY_*` 与现有 `VLM_*` 完全分开。
- `VLM_*` 继续只服务 `process_chunks`。
- `.env.example` 中必须为新增变量补充中文注释。

## 报告结构设计

最终文件仍为 `video_summary.md`，整体结构固定为：

```md
# 视频总结报告

## 总体摘要
用 2-4 段概括整个视频的核心内容、主线和结论。

## 关键主题
- 主题 1
- 主题 2
- 主题 3

## 分章节内容

### 章节 1：<章节标题>
本章节总结...

### 章节 2：<章节标题>
本章节总结...
```

结构约束：

- `# 视频总结报告` 由代码固定写入，避免模型输出顶层标题不稳定。
- `总体摘要` 用于快速知道视频主要讲了什么。
- `关键主题` 用于快速列出视频涉及的几个核心主题。
- `分章节内容` 用于按主题或叙事推进进一步理解视频。
- “章节”不是机械等于 chunk，而是允许模型将多个连续 chunk 归并成更高层章节。

内容约束：

- 报告只描述视频内容，不描述处理过程。
- 不显式标注哪些内容来自画面、哪些内容来自语音。
- 不按 chunk 逐条罗列。
- 不输出 JSON、元解释或提示词复述。

## Summary 输入设计

summary 模型输入只包含文本，不包含图片。

输入按 chunk 顺序组织，每个 chunk 使用固定文本块：

```text
## Chunk 001
时间范围: 00:00:00 - 00:02:00

ASR:
- ...
- ...

内容理解:
...
```

其中：

- `Chunk 001` 使用固定宽度编号，便于阅读。
- `时间范围` 直接使用 chunk 文件中的 `ts_start` 和 `ts_end`。
- `ASR` 来自当前 chunk 的 `asr_segments`。
- `内容理解` 来自当前 chunk 的 `chunk_description`。

设计原因：

- `chunk_description` 提供更高层的内容归纳。
- `ASR` 提供语义细节和表述原意。
- 两者一起输入，能避免只看描述过于抽象，也避免只看字幕丢失上下文归纳。

## Prompt 设计

### system message

`system` message 只放稳定规则，不包含具体视频数据。职责：

- 定义模型角色为视频内容总结助手。
- 明确目标是总结整段视频的内容，而不是重写 chunk 数据。
- 要求输出聚焦“视频讲了什么”。
- 要求章节按主题或叙事推进归并，而不是按 chunk 顺序机械拆章。
- 要求输出为干净 Markdown，不输出 JSON 或额外解释。

### user message

`user` message 提供完整 chunk 串联文本，内容包括：

- 视频基本说明，例如输入是同一个视频的完整分段理解结果。
- 全部 chunk 的顺序化文本块。
- 明确输出要求：
  - 总体摘要控制在 2-4 段。
  - 关键主题控制在 3-6 条。
  - 分章节内容控制在 3-8 章。
  - 每章只回答“这一部分主要讲了什么”。

### 输出约束

模型返回内容应为 Markdown 正文，不包含顶层标题。建议结构为：

```md
## 总体摘要
...

## 关键主题
...

## 分章节内容
...
```

若模型输出偏离预期，代码层不尝试复杂修复；第一版只做最小完整性校验并原样写入标题后的正文。

## 模块改动

### 修改文件

- `video_reader/config.py`
  - 增加 `SUMMARY_*` 配置读取。

- `video_reader/vlm_client.py`
  - 保留底层 OpenAI 风格请求能力。
  - 将接口语义调整为可同时服务 `process_chunks` 与 `summary`。
  - 避免继续只暴露 `describe_chunk(...)` 这种过窄命名。

- `video_reader/steps/summary.py`
  - 从占位拼接逻辑改为真实 LLM 总结流程。
  - 负责读取 chunk、校验输入、调用 prompt builder、调用 client、原子写入 `video_summary.md`。

- `.env.example`
  - 新增 `SUMMARY_*` 变量及中文注释。

- `README.md`
  - 补充 summary 独立模型配置说明。
  - 说明最终 summary 会访问远端 summary 模型服务。

- `video_reader/README.md`
  - 若对外接口描述发生变化，补充 summary 相关职责说明。

- `video_reader/steps/README.md`
  - 将 `summary.run(paths, input_video)` 的描述更新为“调用独立 LLM 总结视频内容并生成 Markdown 报告”。

### 新增文件

- `video_reader/summary_prompt.py`
  - 负责构造 summary 的 `system` / `user` messages。
  - 负责把 chunk 列表组织成稳定文本输入。

## Summary 步骤处理流程

`summary.run(paths, input_video, settings)` 的处理步骤：

1. 读取并排序所有 `chunks/*.json`。
2. 若没有 chunk 文件，抛出异常。
3. 校验所有 chunk 都满足：
   - `processed = true`
   - `chunk_description` 非空
4. 基于 `settings` 中的 `SUMMARY_*` 配置创建 summary client。
5. 调用 `summary_prompt` 生成消息。
6. 调用模型获取 Markdown 正文。
7. 组装最终文件内容：
   - 第一行固定为 `# 视频总结报告`
   - 后续拼接模型返回正文
8. 使用临时文件原子替换写入 `video_summary.md`。

## 错误处理

第一版 summary 错误处理保持简单直接：

- 没有 chunk 文件：步骤失败。
- 存在未处理 chunk：步骤失败。
- HTTP 非 2xx：步骤失败。
- 请求超时：步骤失败。
- 响应体缺少文本：步骤失败。
- 模型返回空内容：步骤失败。

由 `Pipeline` 统一负责：

- 打印步骤失败日志。
- 将 `state.json` 标记为 `stopped`。
- 记录 `summary failed: ...` 一类错误原因。

本阶段不做：

- 自动重试。
- 多次 fallback 到其他模型。
- 中间 summary checkpoint。
- 对模型 Markdown 结果做复杂纠偏。

## 续跑语义

- `summary` 仍是单步骤原子产出。
- 只有 `video_summary.md` 成功落盘后，该步骤才算完成。
- 若 summary 失败，现有任务目录中的 chunk 文件保持不变。
- 再次执行 `run` 时，pipeline 会从 `summary` 重新开始。

这样可以保持：

- `process_chunks` 和 `summary` 的职责边界清晰。
- `state.json` 仍然只维护步骤级状态。
- 失败恢复路径简单可预测。

## 测试设计

需要新增或调整的测试范围：

### 配置测试

- 能正确读取 `SUMMARY_BASE_URL`。
- 能正确读取 `SUMMARY_MODEL`。
- `SUMMARY_TIMEOUT_SECONDS` 默认值为 `300`。
- 能正确读取 `SUMMARY_API_KEY`。

### prompt 测试

- 生成的 `system` message 包含固定总结规则。
- `user` message 中包含每个 chunk 的时间范围、ASR 和 `chunk_description`。
- chunk 顺序与输入顺序一致。
- 输出要求中包含“总体摘要、关键主题、分章节内容”的结构约束。

### client 测试

- `summary` 能复用通用聊天补全接口。
- 若 client 接口命名调整，原有 `process_chunks` 的请求测试也要同步更新。

### step 测试

- mock LLM 返回 Markdown 正文时，能正确生成 `video_summary.md`。
- 生成结果包含固定顶层标题。
- 若没有 chunk 文件，抛出异常。
- 若存在未处理完成的 chunk，抛出异常。
- 若模型返回空文本，抛出异常。

## 风险与取舍

- 把所有 chunk 内容一次性送入 summary 模型，后续可能遇到超长视频的上下文长度问题；但对于当前阶段，这比提前做多轮压缩链路更简单直接。
- 不对模型输出做复杂结构修复，意味着 Markdown 格式稳定性高度依赖 prompt；这是第一版可以接受的取舍。
- 复用现有 client 实现而不立刻大规模重命名文件，可以降低改动扩散；命名会略显保守，但总体更稳。

## 实现顺序建议

1. 扩展 `Settings` 与 `.env.example`。
2. 新增 `video_reader/summary_prompt.py`。
3. 将底层 client 接口调整为通用聊天补全语义。
4. 改造 `video_reader/steps/summary.py` 接入真实 LLM 总结。
5. 更新测试。
6. 最后更新 README 和步骤文档。
