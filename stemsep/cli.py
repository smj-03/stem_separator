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


@app.command(help="Run the web app: REST API and the built frontend (frontend/dist).")
def serve(
    host: Annotated[str, typer.Option(help="Interface to listen on.")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Port to listen on.")] = 8000,
    device: Annotated[str | None, typer.Option(help="cpu, mps or cuda (default: auto).")] = None,
    data_dir: Annotated[
        Path, typer.Option(help="Directory for uploaded songs and separated stems.")
    ] = Path("data/web"),
    max_upload_mb: Annotated[int, typer.Option(min=1, help="Upload size limit in MB.")] = 500,
) -> None:
    """Uruchamia serwer HTTP z API; separacje wykonują się po kolei w wątku w tle."""
    # Import leniwy: FastAPI i uvicorn są potrzebne tylko tej komendzie
    import uvicorn

    from stemsep.api import create_app

    web_app = create_app(data_dir=data_dir, device=device, max_upload_mb=max_upload_mb)
    # Jeden proces: kolejka zadań i załadowany model żyją w pamięci serwera
    uvicorn.run(web_app, host=host, port=port)


if __name__ == "__main__":
    app()
