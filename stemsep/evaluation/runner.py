"""Uruchamianie powtarzalnej ewaluacji modeli separacji na zbiorze MUSDB18-HQ.

Zgodnie z protokołem SiSEC18 wynik pojedynczego utworu to mediana metryk po 1-sekundowych
oknach, a wynik modelu dla danego stemu to mediana tych median po wszystkich utworach.
Wyniki dopisują się do CSV po każdym utworze, dzięki czemu długą ewaluację można bezpiecznie
wznowić po przerwaniu.
"""

from collections.abc import Callable
import gc
from pathlib import Path
import sys

import musdb
import pandas as pd

from stemsep.evaluation.metrics import (
    FOUR_STEM_TARGETS,
    METRICS,
    TWO_STEM_TARGETS,
    EvalMode,
    ModeOption,
    evaluate_estimates,
    prepare_estimates,
    resolve_mode,
)
from stemsep.evaluation.resources import ResourceMonitor
from stemsep.separation.base import BaseSeparator

COLUMNS = [
    "model",
    "mode",
    "device",
    "track",
    "target",
    *METRICS,
    "duration_s",
    "separation_s",
    "rtf",
    "peak_ram_mb",
    "peak_vram_mb",
]

TrackCallback = Callable[[int, int, str, list[dict]], None]
TrackStartCallback = Callable[[int, int, str], None]


def load_tracks(root: Path, subset: str = "test", limit: int | None = None) -> list:
    """Wczytuje posortowaną listę utworów MUSDB18-HQ (WAV); audio ładuje się leniwie."""
    db = musdb.DB(root=str(root), is_wav=True, subsets=subset)
    tracks = sorted(db.tracks, key=lambda t: t.name)
    if limit is not None:
        tracks = tracks[:limit]
    if not tracks:
        raise FileNotFoundError(f"No MUSDB18-HQ tracks found in {root / subset}")
    return tracks


def output_csv_path(out_dir: Path, model_name: str, subset: str, mode: EvalMode) -> Path:
    """Wyznacza ścieżkę pliku CSV z wynikami (osobną dla 4stems i 2stems)."""
    safe_model = model_name.replace("/", "_")
    suffix = "" if mode == "4stems" else f"_{mode}"
    return out_dir / f"eval_{safe_model}_{subset}{suffix}.csv"


def evaluate_track(separator: BaseSeparator, track, mode: EvalMode) -> list[dict]:
    """Separuje jeden utwór, mierzy czas i pamięć oraz zwraca wiersze wyników po jednym na stem."""
    # musdb przechowuje audio jako (próbki, kanały), a BaseSeparator oczekuje (kanały, próbki)
    mix = track.audio.T

    # Mierzymy wyłącznie samą separację (bez odczytu dysku i bez liczenia metryk museval)
    with ResourceMonitor(device=separator.device) as monitor:
        result = separator.separate_waveform(mix, track.rate)
    assert monitor.stats is not None
    stats = monitor.stats

    if result.sample_rate != track.rate:
        raise ValueError(
            f"Model outputs {result.sample_rate} Hz, but MUSDB18-HQ is {track.rate} Hz"
        )

    estimates = prepare_estimates(result.stems, mode)
    scores = evaluate_estimates(track, estimates)

    duration_s = track.audio.shape[0] / track.rate
    rtf = stats.wall_s / duration_s if duration_s > 0 else float("nan")
    target_order = FOUR_STEM_TARGETS if mode == "4stems" else TWO_STEM_TARGETS

    rows: list[dict] = []
    for target in target_order:
        if target not in scores:
            continue
        rows.append(
            {
                "model": separator.name,
                "mode": mode,
                "device": separator.device,
                "track": track.name,
                "target": target,
                **scores[target],
                "duration_s": duration_s,
                "separation_s": stats.wall_s,
                "rtf": rtf,
                "peak_ram_mb": stats.peak_ram_mb,
                "peak_vram_mb": stats.peak_vram_mb,
            }
        )
    return rows


def pending_tracks(
    tracks: list,
    out_csv: Path,
    model_name: str,
    mode: EvalMode,
    *,
    overwrite: bool = False,
) -> list:
    """Zwraca utwory, których wyniki (dla danego modelu i trybu) nie ma jeszcze w pliku CSV."""
    if overwrite or not out_csv.exists():
        return list(tracks)

    existing = pd.read_csv(out_csv)
    if "mode" in existing.columns and "model" in existing.columns:
        mask = (existing["model"] == model_name) & (existing["mode"] == mode)
        done = set(existing.loc[mask, "track"])
    else:
        done = set(existing["track"])
    return [track for track in tracks if track.name not in done]


def evaluate(
    separator: BaseSeparator,
    tracks: list,
    out_csv: Path,
    *,
    mode: ModeOption = "auto",
    overwrite: bool = False,
    on_track: TrackCallback | None = None,
    on_track_start: TrackStartCallback | None = None,
) -> pd.DataFrame:
    """Ocenia model na podanych utworach i dopisuje wyniki do pliku CSV.

    Utwory już obecne w pliku CSV (dla tego samego modelu i trybu) są pomijane,
    chyba że podano overwrite=True. on_track_start jest wołane przed separacją utworu,
    a on_track po zapisaniu jego wyników.
    """
    resolved_mode = resolve_mode(separator.stem_names, mode)
    if overwrite and out_csv.exists():
        out_csv.unlink()

    pending = pending_tracks(tracks, out_csv, separator.name, resolved_mode)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    for idx, track in enumerate(pending, start=1):
        if on_track_start is not None:
            on_track_start(idx, len(pending), track.name)
        rows = evaluate_track(separator, track, resolved_mode)
        pd.DataFrame(rows, columns=COLUMNS).to_csv(
            out_csv, mode="a", header=not out_csv.exists(), index=False
        )
        if on_track is not None:
            on_track(idx, len(pending), track.name, rows)

    names = {track.name for track in tracks}
    df = pd.read_csv(out_csv)
    mask = df["track"].isin(names)
    if "model" in df.columns:
        mask &= df["model"] == separator.name
    if "mode" in df.columns:
        mask &= df["mode"] == resolved_mode
    return df.loc[mask].reset_index(drop=True)


def summarize_model(df: pd.DataFrame) -> pd.DataFrame:
    """Agregacja SiSEC18: mediana po utworach dla każdego stemu oraz wiersz 'average'."""
    metric_cols = [m for m in METRICS if m in df.columns]
    grouped = df.groupby("target")[metric_cols].median()

    # Stała kolejność stemów zamiast alfabetycznej (czytelniej w tabelach i pracy)
    present = list(grouped.index)
    canonical = [t for t in (*FOUR_STEM_TARGETS, "accompaniment") if t in present]
    extras = [t for t in present if t not in canonical]
    ordered = grouped.loc[canonical + extras].copy()
    ordered.loc["average"] = ordered.mean(axis=0)
    return ordered


def realtime_factor(df: pd.DataFrame) -> float:
    """Stosunek łącznego czasu separacji do długości audio (< 1 = szybciej niż czas rzeczywisty)."""
    per_track = df.drop_duplicates(["model", "track"] if "model" in df.columns else ["track"])
    total_duration = float(per_track["duration_s"].sum())
    if total_duration <= 0:
        return float("nan")
    return float(per_track["separation_s"].sum() / total_duration)


def release_memory() -> None:
    """Zwalnia pamięć Pythona i cache CUDA między kolejnymi modelami w jednej serii pomiarów."""
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()
