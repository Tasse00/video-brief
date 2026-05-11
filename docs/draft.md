
## 目标
构建一个python命令行程序，帮助我快速理解视频。

## 使用场景
这个程序应该是一个 cli 工具，首先我会准备好需要理解的视频文件作为 input 。然后我会使用该 cli 工具处理此视频，该视频处理的中间产物、处理进度、最终产物都存储在一个文件夹中。我会使用 cli ，cli会基于该文件夹知道目前的进展并继续处理，我可以通过cli查看该文件夹的处理状态、查看最终报告。

## 设计要点
- 基于文件夹来管理理解任务，中间产物、处理状态、最终产物都以文件方式存在，方便直观理解。
- 抽帧供大模型理解视频内容，滑动窗口增量理解视频产出chunk描述，所有chunk完成后统一进行summary。


## 文件夹组织结构
```
understand-video-260511171040/
  state.json                     <- 记录任务处理状态
  downsampled.mp4                <- 将原始视频下采样后的
  segments.json                  <- 带时间戳的语音文字
  frames/
    00000.jpg                    <- 以所代表时间点的时间戳作为文件名的图片
  chunks/
    001.json                     <- chunk 定义
  video_summary.md               <- 最终的视频报告
  
```

state.json 
``` json
{
	"input_video": "/path/to/video" , // 目标视频
	"status": "pending", // pending、processing、stopped、finished
	"stop_reason": "...", // 最近一次停止的时间,
	"steps": {
		// 是否已经完成下采样，
		// out: downsampled.mp4
		"downsample": false, 
		
		// 是否已经完成抽帧
		// deps: 下采样后的视频
		// out: images/...
		"extract_frames": false, 
		
		// 是否完成了音频文字识别
		// deps: 下采样后的视频
		// out: segments.json
		"asr": false,
		
		// 是否完成了 chunk 组织
		// deps: 音频文字识别、抽帧
		// out: chunks
		"make_chunk": false,
		
		// 是否处理了全部 chunk 
		// deps: chunk划分
		// out: chunks中每个chunk的description字段描述视频内容。
		"process_chunk": false,
		
		// 是否已经产出了视频理解的总结报告
		// deps: 处理完了所有chunk
		// out: video_summary.md
		"summary": false,
	}
}
```

Chunk Json内容
```json
{
	"idx": 1, // 第几个 chunk （从1开始）。
	"ts_start": "00:00:00", // 本 chunk 开始时间
	"ts_end": "00:02:00", // 本 chunk 结束时间
	"frames": [ // 属于本 chunk 的视频帧
		"00000.jpg",
		"00001.jpg",
	],
	"asr_segments": [
		{
			"start": 0.0, // 开始时间 (ms)
			"end": 1000.0, // 结束时间 (ms)
			"text": "....", // 本句时间
		}
	],
	"processed": false, // 是否已经处理了这部分
	"chunk_description": "...",  // 视频内容描述
}
```

## 基于滑动时间窗口的Chunk理解

每次理解时需要提供给VLM的上下文结构（非最终版本，只体现信息结构）
instructions
```
## 你的角色
...

## 你的任务
... （产出本 chunk 的 description）
```

user message
```
## 前 N 个 Chunk 的理解

### Chunk 005
时间范围: 00:08:00 - 00:10:00
音频字幕:
- [00:07:58 - 00:08:02] 我今天...
- ...
内容理解: 演讲.....

### Chunk 006
时间范围: 00:10:00 - 00:12:00
音频字幕:
- [00:010:02 - 00:10:08] 听说...
- ...
内容理解: 向.....


## 本次处理内容
Chunk 007
时间范围: 00:12:00 - 00:14:00

图片对应的视频位置
- 图片1 [00:12:00]
- 图片2 [00:12:01]
- ...

Chunk 对应的音频内容
- 00:11:58-00:12:10: 大家好，今天我们来学习Python异步编程
- 00:12:13-00:12:18: 讲解代码结构和async关键字的作用
- ...
```

## 已决定的技术选型
- 使用 faster-whipser 进行 asr （已安装）
- 使用 typer 开发 cli 程序 （已安装）
- 使用 pydantic-settings 读取 .env 中的配置
- 所有环境变量在 .env.example 中维护
