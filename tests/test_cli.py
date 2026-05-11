from pathlib import Path

from typer.testing import CliRunner

from video_reader.cli import app


def test_cli_help_shows_commands():
    runner = CliRunner()

    result = runner.invoke(app, ["--help"])

    assert result.exit_code == 0
    assert "init" in result.output
    assert "run" in result.output
    assert "status" in result.output
    assert "report" in result.output


def test_init_creates_task_state(tmp_path):
    runner = CliRunner()
    input_video = tmp_path / "input.mp4"
    task_dir = tmp_path / "task"
    input_video.write_bytes(b"video")

    result = runner.invoke(app, ["init", str(input_video), "-o", str(task_dir)])

    assert result.exit_code == 0
    assert (task_dir / "state.json").exists()
    assert "任务已创建" in result.output


def test_init_rejects_non_empty_task_dir(tmp_path):
    runner = CliRunner()
    input_video = tmp_path / "input.mp4"
    task_dir = tmp_path / "task"
    input_video.write_bytes(b"video")
    task_dir.mkdir()
    (task_dir / "existing.txt").write_text("x", encoding="utf-8")

    result = runner.invoke(app, ["init", str(input_video), "-o", str(task_dir)])

    assert result.exit_code != 0
    assert "任务目录已存在且非空" in result.output


def test_status_shows_next_step(tmp_path):
    runner = CliRunner()
    input_video = tmp_path / "input.mp4"
    task_dir = tmp_path / "task"
    input_video.write_bytes(b"video")
    runner.invoke(app, ["init", str(input_video), "-o", str(task_dir)])

    result = runner.invoke(app, ["status", str(task_dir)])

    assert result.exit_code == 0
    assert "状态: pending" in result.output
    assert "下一个步骤: downsample" in result.output


def test_report_prints_existing_summary(tmp_path):
    runner = CliRunner()
    task_dir = tmp_path / "task"
    task_dir.mkdir()
    (task_dir / "video_summary.md").write_text("# 视频理解报告\n", encoding="utf-8")

    result = runner.invoke(app, ["report", str(task_dir)])

    assert result.exit_code == 0
    assert "# 视频理解报告" in result.output
