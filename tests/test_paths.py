from pathlib import Path

from video_reader.paths import TaskPaths


def test_task_paths_are_under_task_dir():
    paths = TaskPaths(Path("/tmp/task"))

    assert paths.state == Path("/tmp/task/state.json")
    assert paths.downsampled_video == Path("/tmp/task/downsampled.mp4")
    assert paths.segments == Path("/tmp/task/segments.json")
    assert paths.frames_dir == Path("/tmp/task/frames")
    assert paths.chunks_dir == Path("/tmp/task/chunks")
    assert paths.summary == Path("/tmp/task/video_summary.md")
