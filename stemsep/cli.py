"""Interfejs wiersza poleceń (CLI) do separacji stemów."""

from pathlib import Path
import time
from typing import Annotated

import typer

from stemsep.separation import get_separator

app = typer.Typer(no_args_is_help=True)


@app.callback(help="Music stem separation toolkit.")
def main() -> None:
    """Główna grupa poleceń CLI."""


@app.command(help="Split a song into stems and write them as WAV files.")
def separate(
    input_path: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    model: Annotated[
        str,
        typer.Option(
            help="Demucs model (htdemucs, htdemucs_ft, mdx_extra, ...) "
            "or Open-Unmix model (umxhq, umx, umxl)."
        ),
    ] = "htdemucs",
    device: Annotated[str | None, typer.Option(help="cpu, mps or cuda (default: auto).")] = None,
    out: Annotated[Path, typer.Option(help="Output root directory.")] = Path("data/processed"),
) -> None:
    """Separuje utwór na stemy i zapisuje je jako pliki WAV."""
    separator = get_separator(model, device=device)

    # Mierzymy sam czas separacji (bez ładowania modelu) - przyda się do porównań.
    start = time.perf_counter()
    result = separator.separate(input_path)
    elapsed = time.perf_counter() - start

    # Wynik trafia do <out>/<model>/<nazwa utworu>/<stem>.wav
    paths = result.save(out / separator.name / input_path.stem)
    for name, path in paths.items():
        typer.echo(f"{name}: {path}")
    typer.echo(f"Separated with {separator.name} on {separator.device} in {elapsed:.1f}s")


@app.command(help="Evaluate a model on MUSDB18-HQ (BSS Eval v4) and save scores to CSV.")
def evaluate(
    model: Annotated[str, typer.Option(help="Model name, same as in 'separate'.")] = "htdemucs",
    device: Annotated[str | None, typer.Option(help="cpu, mps or cuda (default: auto).")] = None,
    root: Annotated[
        Path,
        typer.Option(exists=True, file_okay=False, help="MUSDB18-HQ root with train/ and test/."),
    ] = Path("data/external/musdb18hq"),
    subset: Annotated[str, typer.Option(help="Dataset split: test or train.")] = "test",
    limit: Annotated[
        int | None, typer.Option(min=1, help="Evaluate only the first N tracks.")
    ] = None,
    out: Annotated[Path, typer.Option(help="Directory for result CSV files.")] = Path("reports"),
) -> None:
    """Ocenia model na MUSDB18-HQ; przerwaną ewaluację można wznowić tą samą komendą."""
    # Import leniwy: musdb, museval i pandas są potrzebne tylko tej komendzie
    from stemsep import evaluation

    # Najpierw dataset, żeby błąd ścieżki pojawił się przed ładowaniem modelu
    tracks = evaluation.load_tracks(root, subset=subset, limit=limit)
    separator = get_separator(model, device=device)
    out_csv = out / f"eval_{separator.name}_{subset}.csv"

    def report(i: int, total: int, name: str, rows: list[dict]) -> None:
        scores = ", ".join(f"{row['target']} {row['SDR']:.2f}" for row in rows)
        typer.echo(f"[{i}/{total}] {name}: SDR {scores} ({rows[0]['separation_s']:.1f}s)")

    typer.echo(f"Evaluating {separator.name} on {len(tracks)} {subset} tracks -> {out_csv}")
    df = evaluation.evaluate(separator, tracks, out_csv, on_track=report)

    typer.echo(f"\nMedian over {df['track'].nunique()} tracks (dB):")
    typer.echo(evaluation.summarize(df).to_string(float_format="%.2f"))
    rtf = evaluation.realtime_factor(df)
    typer.echo(f"Real-time factor on {separator.device}: {rtf:.3f}")


if __name__ == "__main__":
    app()
