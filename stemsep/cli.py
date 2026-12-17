"""Interfejs wiersza poleceń (CLI) do separacji stemów."""

from pathlib import Path
import time
from typing import Annotated

import typer

from stemsep.separation import get_separator

app = typer.Typer(no_args_is_help=True)

# Opcje trybu chmurowego; zmienne środowiskowe ustawia usługa systemd na instancji EC2
BucketOption = Annotated[
    str | None, typer.Option(envvar="STEMSEP_BUCKET", help="S3 bucket for songs and stems.")
]
QueueUrlOption = Annotated[
    str | None, typer.Option(envvar="STEMSEP_QUEUE_URL", help="SQS queue URL for jobs.")
]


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
    bucket: BucketOption = None,
    queue_url: QueueUrlOption = None,
    password: Annotated[
        str | None,
        typer.Option(
            envvar="STEMSEP_PASSWORD",
            help="Require this password (HTTP Basic Auth). Set it when the server is public.",
        ),
    ] = None,
) -> None:
    """Uruchamia serwer HTTP z API.

    Bez --bucket separacje wykonują się po kolei w wątku w tle; z --bucket i --queue-url
    zadania trafiają do S3 i SQS, a liczy je `stemsep worker`.
    """
    if bool(bucket) != bool(queue_url):
        raise typer.BadParameter("--bucket and --queue-url must be given together")
    # Import leniwy: FastAPI i uvicorn są potrzebne tylko tej komendzie
    import uvicorn

    from stemsep.api import create_app

    web_app = create_app(
        data_dir=data_dir,
        device=device,
        max_upload_mb=max_upload_mb,
        bucket=bucket,
        queue_url=queue_url,
        password=password,
    )
    # Jeden proces: kolejka zadań i załadowany model żyją w pamięci serwera
    uvicorn.run(web_app, host=host, port=port)


@app.command(help="Process separation jobs from the SQS queue and upload stems to S3.")
def worker(
    bucket: BucketOption = None,
    queue_url: QueueUrlOption = None,
    device: Annotated[str | None, typer.Option(help="cpu, mps or cuda (default: auto).")] = None,
) -> None:
    """Wątek roboczy trybu chmurowego; działa do zatrzymania procesu."""
    if not bucket or not queue_url:
        raise typer.BadParameter("--bucket and --queue-url (or STEMSEP_* env vars) are required")
    import logging

    from stemsep.api.cloud import Worker

    logging.basicConfig(level=logging.INFO)
    typer.echo(f"Waiting for jobs on {queue_url}")
    Worker(bucket, queue_url, get_separator, device).run()


if __name__ == "__main__":
    app()
