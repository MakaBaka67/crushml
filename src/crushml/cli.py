"""Command-line interface for crushml."""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from crushml import __version__
from crushml.engine import CrushConfig, run_crush
from crushml.server import serve_dashboard

app = typer.Typer(
    name="crushml",
    help="One-command ML model quantizer, benchmarker, and edge/browser bundler.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()


def _print_variants(result_dict: dict) -> None:
    table = Table(title=f"crushml Compression Sweep ({result_dict['backend']})")
    table.add_column("Variant", style="bold magenta")
    table.add_column("DType")
    table.add_column("Size (KB)", justify="right")
    table.add_column("Saved", justify="right")
    table.add_column("Accuracy", justify="right")
    table.add_column("Cosine Sim", justify="right")
    table.add_column("Flips", justify="right")
    table.add_column("p50 (ms)", justify="right")

    rec = result_dict["recommended_variant"]
    for v in result_dict["variants"]:
        name = f"{v['variant']} ★" if v["variant"] == rec else v["variant"]
        acc = f"{v['accuracy']:.4f}" if v["accuracy"] is not None else "n/a"
        table.add_row(
            name,
            v["dtype"],
            f"{v['size_kb']:.2f}",
            f"{v['size_reduction_pct']:.1f}%",
            acc,
            f"{v['cosine_sim']:.5f}",
            str(v["flipped_samples"]),
            f"{v['p50_ms']:.4f}",
        )
    console.print(table)


@app.command()
def run(
    model_path: str = typer.Argument(
        "", help="Path to .onnx, .pt/.pth, or .pkl model (omit with --demo)."
    ),
    input_shape: str = typer.Option(
        "1,16", "--input-shape", help="Comma-separated input tensor shape."
    ),
    output_dir: str = typer.Option(
        ".crushml", "--output", "-o", help="Output directory for artifacts."
    ),
    max_drop: float = typer.Option(
        0.03, "--max-drop", help="Max allowed accuracy drop when auto-picking."
    ),
    seed: int = typer.Option(42, "--seed", help="Random seed."),
    demo: bool = typer.Option(False, "--demo", help="Run a built-in zero-setup quantization demo."),
    ui: bool = typer.Option(
        False, "--ui", help="Launch local Pareto Frontier & deploy code studio."
    ),
    port: int = typer.Option(8585, "--port", help="Port for --ui dashboard."),
) -> None:
    """Quantize a model across precisions, measure drift/latency, and emit deploy code."""
    if not demo and not model_path:
        console.print("[red]Error:[/red] Provide a model path (.onnx / .pt / .pkl) or pass --demo.")
        raise typer.Exit(code=2)

    shape = [int(x.strip()) for x in input_shape.split(",") if x.strip()]
    config = CrushConfig(
        model_path=model_path,
        input_shape=shape,
        output_dir=output_dir,
        max_accuracy_drop=max_drop,
        seed=seed,
        demo=demo,
    )

    with console.status("[bold magenta]Running crushml quantization sweep...[/bold magenta]"):
        result = run_crush(config)

    _print_variants(result.to_dict())
    console.print(
        Panel.fit(
            f"[bold green]Recommended:[/bold green] {result.recommended_variant}\n"
            f"[bold]Size:[/bold] {result.baseline_size_kb:.2f} KB -> {result.best_size_kb:.2f} KB "
            f"([bold cyan]{result.compression_ratio}x smaller[/bold cyan])\n"
            f"[bold]Artifact:[/bold] {result.best_artifact_path}\n"
            f"[bold]Python:[/bold]   {result.python_snippet_path}\n"
            f"[bold]Web/TS:[/bold]   {result.ts_snippet_path}\n"
            f"[bold]Report:[/bold]   {result.report_path}",
            title="crushml Summary",
        )
    )

    if ui:
        console.print(
            f"[bold magenta]Studio running at http://127.0.0.1:{port} "
            "(Ctrl+C to stop)[/bold magenta]"
        )
        serve_dashboard(Path(result.results_path), port=port, open_browser=True)


@app.command()
def ui(
    results_file: Path = typer.Argument(..., help="Path to an existing crushml results.json."),
    port: int = typer.Option(8585, "--port", help="Port for local studio."),
    no_browser: bool = typer.Option(False, "--no-browser", help="Do not auto-open browser."),
) -> None:
    """Open the interactive crushml studio for a saved results.json."""
    if not results_file.exists():
        console.print(f"[red]File not found:[/red] {results_file}")
        raise typer.Exit(code=1)
    console.print(f"[bold magenta]Serving {results_file} at http://127.0.0.1:{port}[/bold magenta]")
    serve_dashboard(results_file, port=port, open_browser=not no_browser)


@app.command()
def version() -> None:
    """Print the crushml version."""
    console.print(f"crushml {__version__}")


if __name__ == "__main__":
    app()
