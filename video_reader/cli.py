"""
@file cli.py
@description Defines the Typer command line interface for Video Reader.

Dependencies:
- Depends on `video_reader.models` for state values displayed by commands.
- Depends on `video_reader.pipeline` for executing the task pipeline.
- Depends on `video_reader.state_store` for reading and writing task state.
"""

from pathlib import Path

import typer

from video_reader.models import ProcessingState, STEP_ORDER, TaskState
from video_reader.pipeline import Pipeline
from video_reader.state_store import StateStore

app = typer.Typer(help="Understand local videos with a resumable file-based pipeline.")


@app.command()
def init(input_video: Path, output: Path = typer.Option(..., "--output", "-o")) -> None:
    if not input_video.exists():
        raise typer.BadParameter(f"输入视频不存在: {input_video}")
    if output.exists() and any(output.iterdir()):
        typer.echo("任务目录已存在且非空")
        raise typer.Exit(code=1)

    output.mkdir(parents=True, exist_ok=True)
    StateStore(output).write(TaskState.create(input_video=input_video.resolve()))
    typer.echo(f"任务已创建: {output}")


@app.command()
def run(task_dir: Path) -> None:
    state = StateStore(task_dir).read()
    if state.status == ProcessingState.FINISHED:
        typer.echo("任务已完成。")
        return
    if state.status == ProcessingState.PROCESSING:
        typer.echo("检测到上次可能异常退出，将按 state.json 继续执行。")

    Pipeline().run(task_dir)
    final_state = StateStore(task_dir).read()
    typer.echo(f"状态: {final_state.status.value}")
    if final_state.stop_reason:
        typer.echo(f"停止原因: {final_state.stop_reason}")


@app.command()
def status(task_dir: Path) -> None:
    store = StateStore(task_dir)
    state = store.read()
    next_step = state.first_incomplete_step()

    typer.echo(f"状态: {state.status.value}")
    typer.echo(f"当前步骤: {state.current_step.value if state.current_step else '-'}")
    typer.echo(f"下一个步骤: {next_step.value if next_step else '-'}")
    if state.stop_reason:
        typer.echo(f"停止原因: {state.stop_reason}")
    typer.echo("步骤:")
    for step in STEP_ORDER:
        marker = "完成" if state.steps.get(step, False) else "未完成"
        typer.echo(f"- {step.value}: {marker}")


@app.command()
def report(task_dir: Path) -> None:
    report_path = task_dir / "video_summary.md"
    if not report_path.exists():
        typer.echo("报告尚未生成，请先完成 summary 步骤。")
        raise typer.Exit(code=1)
    typer.echo(report_path.read_text(encoding="utf-8"))


def main() -> None:
    app()
