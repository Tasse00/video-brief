"""
@file main.py
@description Provides a script entrypoint that delegates to the Video Reader CLI.

Dependencies:
- Depends on `video_reader.cli` for the Typer application entrypoint.
"""

from video_reader.cli import main


if __name__ == "__main__":
    main()
