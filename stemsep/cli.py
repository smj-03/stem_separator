"""Interfejs wiersza poleceń (CLI) do separacji stemów."""

from pathlib import Path
import time
from typing import Annotated

import typer

from stemsep.separation import get_separator

app = typer.Typer(no_args_is_help=True)


# Ustawienia AWS; skrypt scripts/aws_setup.sh zapisuje je w .env.aws (.env.aws.dev),
# a usługa systemd na instancji EC2 w /etc/stemsep.env
def _env_option(envvar: str, help: str):
    return Annotated[str | None, typer.Option(envvar=envvar, help=help, show_default=False)]


BucketOption = _env_option("STEMSEP_BUCKET", "S3 bucket for songs and stems.")
QueueUrlOption = _env_option("STEMSEP_QUEUE_URL", "SQS queue URL for jobs.")
TableOption = _env_option("STEMSEP_TABLE", "DynamoDB table with job status.")


def _require(**values: str | None) -> None:
    missing = [name for name, value in values.items() if not value]
    if missing:
        options = ", ".join("--" + name.replace("_", "-") for name in missing)
        raise typer.BadParameter(f"Missing {options} (or the STEMSEP_* env vars from .env.aws)")


@app.callback(help="Music stem separation toolkit.")
def main() -> None:
    """Główna grupa poleceń CLI."""


@app.command(help="Split a song into stems and write them as WAV files.")
def separate(
    input_path: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    model: Annotated[
        str,
        typer.Option(
            help="Demucs model (htdemucs, htdemucs_ft, mdx_extra, ...), "
            "KUIELab MDX-Net (mdx-a, mdx-b), "
            "Open-Unmix model (umxhq, umx, umxl) "
            "or Spleeter variant (spleeter-2stems, spleeter-4stems, spleeter-5stems)."
        ),
    ] = "htdemucs",
    device: Annotated[
        str | None, typer.Option(help="cpu, mps or cuda (default: auto; ignored by Spleeter).")
    ] = None,
    out: Annotated[Path, typer.Option(help="Output root directory.")] = Path("data/processed"),
) -> None:
    """Separuje utwór na stemy i zapisuje je jako pliki WAV."""
    separator = get_separator(model, device=device, progress=True)

    # Mierzymy sam czas separacji (bez ładowania modelu) - przyda się do porównań.
    # Uwaga: dla Spleetera czas obejmuje też start podprocesu i ładowanie TensorFlow.
    start = time.perf_counter()
    result = separator.separate(input_path)
    elapsed = time.perf_counter() - start

    # Wynik trafia do <out>/<model>/<nazwa utworu>/<stem>.wav
    paths = result.save(out / separator.name / input_path.stem)
    for name, path in paths.items():
        typer.echo(f"{name}: {path}")
    typer.echo(f"Separated with {separator.name} on {separator.device} in {elapsed:.1f}s")


@app.command(help="Run the web app: REST API with Cognito login and the built frontend.")
def serve(
    host: Annotated[str, typer.Option(help="Interface to listen on.")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Port to listen on.")] = 8000,
    public_url: Annotated[
        str,
        typer.Option(
            envvar="STEMSEP_PUBLIC_URL",
            help="Address users open; must match the Cognito callback URL.",
        ),
    ] = "http://localhost:8000",
    max_upload_mb: Annotated[int, typer.Option(min=1, help="Upload size limit in MB.")] = 500,
    bucket: BucketOption = None,
    queue_url: QueueUrlOption = None,
    table: TableOption = None,
    cognito_domain: _env_option("STEMSEP_COGNITO_DOMAIN", "Cognito hosted UI URL.") = None,
    cognito_pool_id: _env_option("STEMSEP_COGNITO_POOL_ID", "Cognito user pool ID.") = None,
    cognito_client_id: _env_option("STEMSEP_COGNITO_CLIENT_ID", "Cognito app client ID.") = None,
    cognito_client_secret: _env_option(
        "STEMSEP_COGNITO_CLIENT_SECRET", "Cognito app client secret."
    ) = None,
) -> None:
    """Uruchamia serwer HTTP z API; separacje wykonuje `stemsep worker`."""
    _require(
        bucket=bucket,
        queue_url=queue_url,
        table=table,
        cognito_domain=cognito_domain,
        cognito_pool_id=cognito_pool_id,
        cognito_client_id=cognito_client_id,
        cognito_client_secret=cognito_client_secret,
    )
    # Import leniwy: FastAPI, boto3 i uvicorn są potrzebne tylko tej komendzie
    import uvicorn

    from stemsep.api import create_app
    from stemsep.api.auth import CognitoAuth
    from stemsep.api.cloud import CloudJobManager, JobStore

    auth = CognitoAuth(
        domain=cognito_domain,
        # Id puli ma postać <region>_<znaki>, np. eu-central-1_AbC123
        region=cognito_pool_id.split("_")[0],
        user_pool_id=cognito_pool_id,
        client_id=cognito_client_id,
        client_secret=cognito_client_secret,
        public_url=public_url,
    )
    jobs = CloudJobManager(JobStore(table, bucket), queue_url)
    web_app = create_app(jobs, auth, max_upload_mb=max_upload_mb)
    typer.echo(f"Open {public_url}")
    uvicorn.run(web_app, host=host, port=port)


@app.command(help="Process separation jobs from the SQS queue and upload stems to S3.")
def worker(
    bucket: BucketOption = None,
    queue_url: QueueUrlOption = None,
    table: TableOption = None,
    device: Annotated[str | None, typer.Option(help="cpu, mps or cuda (default: auto).")] = None,
) -> None:
    """Wykonuje zadania z kolejki po kolei; działa do zatrzymania procesu."""
    _require(bucket=bucket, queue_url=queue_url, table=table)
    import logging

    from stemsep.api.cloud import JobStore
    from stemsep.worker import Worker

    logging.basicConfig(level=logging.INFO)
    typer.echo(f"Waiting for jobs on {queue_url}")
    Worker(JobStore(table, bucket), queue_url, get_separator, device).run()


if __name__ == "__main__":
    app()
