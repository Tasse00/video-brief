"""
@file cli.py
@description Defines the Typer command line interface for Video Reader.

Dependencies: none
"""

import typer

app = typer.Typer(help="Understand local videos with a resumable file-based pipeline.")


@app.command()
def init(input_video: str, output: str = typer.Option(..., "--output", "-o")) -> None:
    typer.echo(f"init {input_video} -> {output}")


@app.command()
def run(task_dir: str) -> None:
    typer.echo(f"run {task_dir}")


@app.command()
def status(task_dir: str) -> None:
    typer.echo(f"status {task_dir}")


@app.command()
def report(task_dir: str) -> None:
    typer.echo(f"report {task_dir}")


def main() -> None:
    app()
