"""Ewaluacja modeli separacji na zbiorze MUSDB18-HQ.

Metryki BSS Eval v4 (SDR, SIR, SAR, ISR) liczy biblioteka museval w oknach 1-sekundowych.
Zgodnie z konwencją SiSEC18 wynik utworu to mediana po oknach, a wynik modelu
to mediana tych median po wszystkich utworach.
"""

from collections.abc import Callable
from pathlib import Path
import time

import musdb
import museval
import numpy as np
import pandas as pd

from stemsep.separation.base import BaseSeparator

METRICS = ["SDR", "SIR", "SAR", "ISR"]
COLUMNS = ["model", "track", "target", *METRICS, "duration_s", "separation_s"]


def load_tracks(root: Path, subset: str = "test", limit: int | None = None) -> list:
    """Wczytuje listę utworów MUSDB18-HQ (format WAV); audio ładuje się dopiero przy użyciu."""
    db = musdb.DB(root=str(root), is_wav=True, subsets=subset)
    tracks = db.tracks if limit is None else db.tracks[:limit]
    if not tracks:
        raise FileNotFoundError(f"No MUSDB18-HQ tracks found in {root / subset}")
    return tracks


def evaluate_track(separator: BaseSeparator, track) -> list[dict]:
    """Separuje jeden utwór i zwraca po jednym wierszu wyników na każdy oceniony stem."""
    # musdb trzyma audio jako (próbki, kanały), a separatory oczekują (kanały, próbki)
    mix = track.audio.T

    # Mierzymy sam czas separacji, bez wczytywania audio i bez liczenia metryk
    start = time.perf_counter()
    result = separator.separate_waveform(mix, track.rate)
    elapsed = time.perf_counter() - start

    if rkraise ValueError(
            f"Model outputs {result.sample_rate} Hz, but MUSDB18-HQ is {track.rate} Hz"
        )

    # Oceniamy tylko stemy, które mają referencję w MUSDB (np. guitar i piano
    # z htdemucs_6s są pomijane). museval oczekuje kształtu (próbki, kanały)
    # i sam wyrównuje długość estymaty do referencji.
    estimates = {name: audio.T for name, audio in result.stems.items() if name in track.targets}
    store = museval.eval_mus_track(track, estimates)

    duration = track.audio.shape[0] / track.rate
    rows = []
    for target in store.scores["targets"]:
        row = {"model": separator.name, "track": track.name, "target": target["name"]}
        for metric in METRICS:
            # Okna, w których referencja jest ciszą, dają NaN, dlatego nanmedian
            values = [float(frame["metrics"][metric]) for frame in target["frames"]]
            row[metric] = float(np.nanmedian(values))
        row["duration_s"] = duration
        row["separation_s"] = elapsed
        rows.append(row)
    return rows


def evaluate(
    separator: BaseSeparator,
    tracks: list,
    out_csv: Path,
    on_track: Callable[[int, int, str, list[dict]], None] | None = None,
) -> pd.DataFrame:
    """Ocenia model na podanych utworach i zapisuje wyniki do CSV.

    Wiersze są dopisywane po każdym utworze, a utwory już obecne w pliku są pomijane,
    więc przerwaną ewaluację (trwającą nawet kilka godzin) można wznowić.
    on_track(nr, liczba, nazwa, wiersze) pozwala np. wypisywać postęp w CLI.
    """
    done = set(pd.read_csv(out_csv)["track"]) if out_csv.exists() else set()
    pending = [track for track in tracks if track.name not in done]
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    for i, track in enumerate(pending, start=1):
        rows = evaluate_track(separator, track)
        pd.DataFrame(rows, columns=COLUMNS).to_csv(
            out_csv, mode="a", header=not out_csv.exists(), index=False
        )
        if on_track is not None:
            on_track(i, len(pending), track.name, rows)

    # Zwracamy tylko utwory z tego wywołania (plik może zawierać też inne)
    names = {track.name for track in tracks}
    df = pd.read_csv(out_csv)
    return df[df["track"].isin(names)].reset_index(drop=True)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Wynik modelu: mediana (po utworach) median z okien, osobno dla każdego stemu."""
    return df.groupby("target")[METRICS].median()


def realtime_factor(df: pd.DataFrame) -> float:
    """Stosunek czasu separacji do długości audio (< 1 oznacza szybciej niż w czasie rzeczywistym)."""
    # Czas separacji jest powtórzony w każdym wierszu utworu, więc bierzemy jeden wiersz na utwór
    per_track = df.drop_duplicates("track")
    return float(per_track["separation_s"].sum() / per_track["duration_s"].sum())
