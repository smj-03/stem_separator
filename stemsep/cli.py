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
            "Open-Unmix model (umxhq, umx, umxl), "
            "Spleeter variant (spleeter-2stems, spleeter-4stems, spleeter-5stems), "
            "or a custom checkpoint path (.pt)."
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


@app.command(help="Evaluate one or more models on MUSDB18-HQ (BSS Eval v4 + SI-SDR) to CSV.")
def evaluate(
    model: Annotated[
        list[str] | None,
        typer.Option(
            help="Model name (repeatable, e.g. --model htdemucs --model mdx-a; default: htdemucs).",
        ),
    ] = None,
    all_4stems: Annotated[
        bool,
        typer.Option(
            "--all-4stems",
            help="Evaluate all 4-stem models from the catalog (cannot be combined with --model).",
        ),
    ] = False,
    mode: Annotated[
        str,
        typer.Option(
            help="Evaluation targets: auto (4stems for 4+ stem models, 2stems for 2-stem models), "
            "4stems (drums/bass/other/vocals) or 2stems (vocals/accompaniment).",
        ),
    ] = "auto",
    device: Annotated[
        str | None, typer.Option(help="cpu, mps or cuda (default: auto; ignored by Spleeter).")
    ] = None,
    root: Annotated[
        Path,
        typer.Option(exists=True, file_okay=False, help="MUSDB18-HQ root with train/ and test/."),
    ] = Path("data/external/musdb18hq"),
    subset: Annotated[str, typer.Option(help="Dataset split: test or train.")] = "test",
    limit: Annotated[
        int | None, typer.Option(min=1, help="Evaluate only the first N tracks (sorted by name).")
    ] = None,
    out: Annotated[Path, typer.Option(help="Directory for result CSV files.")] = Path("reports"),
    overwrite: Annotated[
        bool,
        typer.Option("--overwrite", help="Re-evaluate tracks instead of resuming existing CSV."),
    ] = False,
    report: Annotated[
        bool,
        typer.Option("--report", help="Generate comparison tables and charts after evaluation."),
    ] = False,
) -> None:
    """Ocenia jeden lub więcej modeli na MUSDB18-HQ; przerwany przebieg można wznowić."""
    # Import leniwy: musdb, museval, pandas i psutil są potrzebne tylko ewaluacji
    from rich.markup import escape
    from rich.progress import (
        BarColumn,
        MofNCompleteColumn,
        Progress,
        SpinnerColumn,
        TextColumn,
        TimeElapsedColumn,
        TimeRemainingColumn,
    )

    from stemsep import evaluation

    if mode not in ("auto", "4stems", "2stems"):
        raise typer.BadParameter("mode must be one of: auto, 4stems, 2stems", param_hint="--mode")
    if all_4stems and model:
        raise typer.BadParameter("Cannot combine --all-4stems with --model")

    if all_4stems:
        from stemsep.api.catalog import FOUR_STEMS, MODELS

        models = [m.id for m in MODELS if set(m.stems) == set(FOUR_STEMS)]
    else:
        models = model or ["htdemucs"]

    # Najpierw wczytujemy listę utworów, żeby błąd ścieżki pojawił się przed ładowaniem wag
    tracks = evaluation.load_tracks(root, subset=subset, limit=limit)

    total_runs = len(models) * len(tracks)
    typer.echo(
        f"Plan: {len(models)} model(s) x {len(tracks)} {subset} track(s) = {total_runs} run(s)"
    )
    typer.echo(f"Models: {', '.join(models)}")

    progress = Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        TextColumn("ETA"),
        TimeRemainingColumn(),
    )
    # progress.console.print wypisuje linie nad paskami, nie rozbijając ich
    echo = progress.console.print

    with progress:
        # Pasek ogólny liczy separacje do wykonania; utwory wznowione z CSV odejmujemy od sumy
        overall = progress.add_task("All models", total=total_runs)
        for idx, model_name in enumerate(models, start=1):
            if idx > 1:
                echo("")
            model_task = progress.add_task(
                f"[{idx}/{len(models)}] loading {escape(model_name)}", total=None
            )
            separator = get_separator(model_name, device=device)
            try:
                resolved_mode = evaluation.resolve_mode(separator.stem_names, mode)
                out_csv = evaluation.output_csv_path(out, separator.name, subset, resolved_mode)
                pending = evaluation.pending_tracks(
                    tracks, out_csv, separator.name, resolved_mode, overwrite=overwrite
                )
                skipped = len(tracks) - len(pending)
                if skipped:
                    progress.update(overall, total=progress.tasks[overall].total - skipped)

                label = f"[{idx}/{len(models)}] {escape(separator.name)}"
                progress.update(model_task, description=label, total=len(pending), completed=0)
                echo(
                    f"Evaluating {separator.name} ({resolved_mode}) on {len(tracks)} {subset} "
                    f"tracks -> {out_csv}",
                    markup=False,
                    highlight=False,
                )
                if skipped:
                    echo(
                        f"Resuming: {skipped} track(s) already evaluated, {len(pending)} left",
                        markup=False,
                        highlight=False,
                    )

                def on_track_start(
                    i: int, total: int, name: str, task=model_task, label=label
                ) -> None:
                    progress.update(task, description=f"{label}: {escape(name)}")

                def on_track(
                    i: int, total: int, name: str, rows: list[dict], task=model_task
                ) -> None:
                    scores = ", ".join(f"{r['target']} {r['SDR']:.2f}" for r in rows)
                    sep_s = rows[0]["separation_s"]
                    ram_mb = rows[0]["peak_ram_mb"]
                    echo(
                        f"[{i}/{total}] {name}: SDR {scores} ({sep_s:.1f}s, RAM {ram_mb:.0f} MB)",
                        markup=False,
                        highlight=False,
                    )
                    progress.advance(task)
                    progress.advance(overall)

                df = evaluation.evaluate(
                    separator,
                    tracks,
                    out_csv,
                    mode=resolved_mode,
                    overwrite=overwrite,
                    on_track=on_track,
                    on_track_start=on_track_start,
                )
                progress.update(model_task, description=label)

                summary = evaluation.summarize_model(df).to_string(float_format="%.2f")
                echo(f"\nMedian over {df['track'].nunique()} tracks (dB):", highlight=False)
                echo(summary, markup=False, highlight=False)
                rtf = evaluation.realtime_factor(df)
                peak_ram = df["peak_ram_mb"].max()
                perf = f"RTF on {separator.device}: {rtf:.3f} | Peak RAM: {peak_ram:.0f} MB"
                if df["peak_vram_mb"].notna().any():
                    perf += f" | Peak VRAM: {df['peak_vram_mb'].max():.0f} MB"
                echo(perf, markup=False, highlight=False)
            finally:
                del separator
                evaluation.release_memory()

    if report:
        typer.echo("")
        _emit_report(out, mode=None if mode == "auto" else mode, subset=subset, charts=True)


@app.command(help="Build comparison CSV/Markdown tables and PNG charts from evaluation CSVs.")
def report(
    in_dir: Annotated[
        Path,
        typer.Option(
            "--dir", exists=True, file_okay=False, help="Directory with eval_*.csv files."
        ),
    ] = Path("reports"),
    mode: Annotated[
        str | None,
        typer.Option(help="Filter by mode: 4stems or 2stems (default: all modes found)."),
    ] = None,
    subset: Annotated[
        str | None, typer.Option(help="Filter by dataset split, e.g. test or train.")
    ] = None,
    charts: Annotated[
        bool, typer.Option("--charts/--no-charts", help="Also generate PNG comparison figures.")
    ] = True,
) -> None:
    """Tworzy zbiorcze tabele CSV/Markdown i wykresy PNG ze wszystkich plików eval_*.csv."""
    if mode is not None and mode not in ("4stems", "2stems"):
        raise typer.BadParameter("mode must be one of: 4stems, 2stems", param_hint="--mode")
    _emit_report(in_dir, mode=mode, subset=subset, charts=charts)


def _emit_report(report_dir: Path, *, mode: str | None, subset: str | None, charts: bool) -> None:
    from stemsep import evaluation

    outputs = evaluation.generate_report(report_dir, mode=mode, subset=subset, charts=charts)
    for current_mode, bundle in outputs.items():
        summary = bundle["summary"]
        typer.echo(f"=== Summary ({current_mode}) ===")
        typer.echo(summary.to_string(index=False, float_format="%.2f"))
        typer.echo(f"Saved: {bundle['csv']}")
        typer.echo(f"Saved: {bundle['markdown']}")
        for fig_path in bundle["figures"]:
            typer.echo(f"Saved: {fig_path}")


@app.command(help="Train a custom 2-stem (vocals / accompaniment) model on MUSDB18-HQ.")
def train(
    data_root: Annotated[
        Path,
        typer.Option(exists=True, file_okay=False, help="MUSDB18-HQ root with train/ and test/."),
    ] = Path("data/external/musdb18hq"),
    out: Annotated[
        Path, typer.Option(help="Output directory for checkpoints and history.csv.")
    ] = Path("checkpoints/vocal_unet"),
    arch: Annotated[str, typer.Option(help="Model architecture from registry (e.g. unet).")] = (
        "unet"
    ),
    base_channels: Annotated[
        int, typer.Option(min=8, help="Base conv channels of the U-Net (e.g. 16 or 32).")
    ] = 32,
    depth: Annotated[
        int, typer.Option(min=2, max=6, help="Number of encoder/decoder levels.")
    ] = 5,
    chunk_s: Annotated[
        float, typer.Option(min=0.5, help="Training chunk duration in seconds.")
    ] = (4.0),
    batch_size: Annotated[int, typer.Option(min=1, help="Batch size.")] = 8,
    epochs: Annotated[int, typer.Option(min=1, help="Total training epochs.")] = 50,
    steps_per_epoch: Annotated[int, typer.Option(min=1, help="Gradient steps per epoch.")] = 200,
    lr: Annotated[float, typer.Option(help="Initial AdamW learning rate.")] = 1e-3,
    device: Annotated[
        str | None, typer.Option(help="cuda, mps or cpu (default: auto cuda -> mps -> cpu).")
    ] = None,
    num_workers: Annotated[int, typer.Option(min=0, help="PyTorch DataLoader workers.")] = 2,
    resume: Annotated[
        Path | None, typer.Option(exists=True, dir_okay=False, help="Checkpoint .pt to resume.")
    ] = None,
) -> None:
    """Trenuje własny model separacji wokalu na MUSDB18-HQ z zapisem najlepszych wag."""
    # Import leniwy: PyTorch i musdb są potrzebne dopiero w momencie treningu
    from stemsep.training import TrainConfig, training_device
    from stemsep.training import train as run_training

    resolved_device = training_device(device)
    cfg = TrainConfig(
        data_root=data_root,
        out_dir=out,
        arch=arch,
        base_channels=base_channels,
        depth=depth,
        chunk_s=chunk_s,
        batch_size=batch_size,
        epochs=epochs,
        steps_per_epoch=steps_per_epoch,
        lr=lr,
        device=resolved_device,
        num_workers=num_workers,
        resume=resume,
    )
    typer.echo(f"Training {cfg.arch} on {resolved_device} -> {cfg.out_dir}")

    def on_epoch(row: dict[str, float]) -> None:
        typer.echo(
            f"Epoch {int(row['epoch']):03d}/{cfg.epochs:03d} | "
            f"train {row['train_loss']:.4f} | val {row['val_loss']:.4f} | "
            f"vocals SI-SDR {row['val_vocals_si_sdr']:.2f} dB | "
            f"acc SI-SDR {row['val_acc_si_sdr']:.2f} dB ({row['epoch_s']:.1f}s)"
        )

    _, best_path = run_training(cfg, on_epoch=on_epoch)
    typer.echo(f"Best checkpoint saved to {best_path}")


if __name__ == "__main__":
    app()
