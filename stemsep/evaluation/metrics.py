"""Metryki jakości separacji: BSS Eval v4 (SDR, SIR, SAR, ISR) oraz SI-SDR.

Metryki BSS Eval v4 liczy oficjalna biblioteka museval (okna 1-sekundowe, konwencja SiSEC18).
SI-SDR (Le Roux i in., ICASSP 2019) jest liczone na takich samych 1-sekundowych oknach
z pominięciem okien ciszy w sygnale referencyjnym, a wynik utworu to mediana po oknach.
"""

from collections.abc import Mapping, Sequence
from typing import Literal

import museval
import numpy as np

BSS_METRICS = ("SDR", "SIR", "SAR", "ISR")
METRICS = (*BSS_METRICS, "SI_SDR")

FOUR_STEM_TARGETS = ("drums", "bass", "other", "vocals")
TWO_STEM_TARGETS = ("vocals", "accompaniment")

EvalMode = Literal["4stems", "2stems"]
ModeOption = Literal["auto", "4stems", "2stems"]

# Próg energii dla okien ciszy (unikamy dzielenia przez 0 i sztucznych wartości +/-inf)
SILENCE_ENERGY_EPS = 1e-12


def _safe_nanmedian(values: Sequence[float] | np.ndarray) -> float:
    """Mediana z pominięciem NaN; zwraca NaN bez ostrzeżenia, gdy wszystkie elementy to NaN."""
    arr = np.asarray(values, dtype=np.float64)
    valid = arr[~np.isnan(arr)]
    if valid.size == 0:
        return float("nan")
    return float(np.median(valid))


def align_length(estimate: np.ndarray, target_len: int) -> np.ndarray:
    """Wyrównuje długość estymaty (kanały, próbki) do target_len przez obcięcie lub zero-padding."""
    n_samples = estimate.shape[-1]
    if n_samples == target_len:
        return estimate
    if n_samples > target_len:
        return estimate[..., :target_len]
    pad_width = [(0, 0)] * (estimate.ndim - 1) + [(0, target_len - n_samples)]
    return np.pad(estimate, pad_width, mode="constant")


def resolve_mode(stem_names: Sequence[str], mode: ModeOption = "auto") -> EvalMode:
    """Wyznacza i waliduje tryb ewaluacji (4stems albo 2stems) na podstawie stemów modelu."""
    if mode not in ("auto", "4stems", "2stems"):
        raise ValueError(
            f"Unknown evaluation mode {mode!r}, choose from 'auto', '4stems', '2stems'"
        )

    names = set(stem_names)
    has_four = set(FOUR_STEM_TARGETS).issubset(names)
    is_two_stem = names in ({"vocals", "accompaniment"}, {"vocals", "other"})

    if mode == "auto":
        if has_four:
            return "4stems"
        if is_two_stem:
            return "2stems"
        raise ValueError(
            f"Cannot infer evaluation mode for model stems {sorted(names)}; "
            "expected 4 canonical stems or vocals + accompaniment/other"
        )

    if mode == "4stems":
        if not has_four:
            missing = sorted(set(FOUR_STEM_TARGETS) - names)
            raise ValueError(
                f"Model outputs {sorted(names)} and cannot be evaluated in 4stems mode "
                f"(missing {missing}); use mode='2stems' or mode='auto'"
            )
        return "4stems"

    # mode == "2stems"
    if "vocals" not in names or len(names) < 2:
        raise ValueError(
            f"Model outputs {sorted(names)} and cannot be evaluated in 2stems mode "
            "(requires 'vocals' and at least one accompaniment stem)"
        )
    return "2stems"


def prepare_estimates(stems: Mapping[str, np.ndarray], mode: EvalMode) -> dict[str, np.ndarray]:
    """Dopasowuje stemy modelu do zestawu celów MUSDB18 dla wybranego trybu.

    - W trybie 4stems dodatkowe ścieżki (np. guitar, piano z htdemucs_6s lub piano ze
      spleeter-5stems) są sumowane do 'other', bo w MUSDB18 te instrumenty należą do 'other'.
    - W trybie 2stems akompaniament to jawny stem 'accompaniment' albo suma wszystkich stemów
      poza 'vocals' (obsługuje zarówno modele 2-stemowe jak spleeter-2stems / własny model,
      jak i bezpośrednie porównanie modeli 4-stemowych w zadaniu wokal/akompaniament).
    """
    if mode == "4stems":
        extra_names = [name for name in stems if name not in FOUR_STEM_TARGETS]
        other = np.asarray(stems["other"], dtype=np.float32)
        if extra_names:
            other = other.copy()
            for extra in extra_names:
                other = other + np.asarray(stems[extra], dtype=np.float32)
        return {
            "drums": np.asarray(stems["drums"], dtype=np.float32),
            "bass": np.asarray(stems["bass"], dtype=np.float32),
            "other": other,
            "vocals": np.asarray(stems["vocals"], dtype=np.float32),
        }

    # mode == "2stems"
    vocals = np.asarray(stems["vocals"], dtype=np.float32)
    if "accompaniment" in stems:
        accompaniment = np.asarray(stems["accompaniment"], dtype=np.float32)
    else:
        acc_parts = [
            np.asarray(audio, dtype=np.float32)
            for name, audio in stems.items()
            if name != "vocals"
        ]
        accompaniment = np.sum(acc_parts, axis=0, dtype=np.float32)
    return {"vocals": vocals, "accompaniment": accompaniment}


def compute_si_sdr_frames(
    reference: np.ndarray,
    estimate: np.ndarray,
    win: int,
    hop: int,
) -> np.ndarray:
    """Liczy SI-SDR (dB) w kolejnych oknach dla sygnału stereo o kształcie (kanały, próbki).

    Używa jednego skalarnego współczynnika skali alfa dla całego wektora stereo w oknie
    (norma Frobeniusa), dzięki czemu kara za zaburzenie balansu L/R zostaje zachowana.
    Okna ciszy w sygnale referencyjnym lub estymacie dostają NaN (zgodnie z museval).
    """
    ref = np.atleast_2d(np.asarray(reference, dtype=np.float64))
    est = align_length(np.atleast_2d(np.asarray(estimate, dtype=np.float64)), ref.shape[-1])
    n_samples = ref.shape[-1]
    if n_samples == 0:
        return np.array([np.nan], dtype=np.float64)

    if n_samples < win:
        starts = [0]
        frame_len = n_samples
    else:
        starts = list(range(0, n_samples - win + 1, hop))
        frame_len = win

    scores = np.full(len(starts), np.nan, dtype=np.float64)
    for idx, start in enumerate(starts):
        r = ref[:, start : start + frame_len].reshape(-1)
        e = est[:, start : start + frame_len].reshape(-1)
        # Usuwamy składową stałą (zero-mean), zgodnie z Le Roux i in. (2019)
        r = r - r.mean()
        e = e - e.mean()

        ref_energy = float(np.dot(r, r))
        est_energy = float(np.dot(e, e))
        if ref_energy <= SILENCE_ENERGY_EPS or est_energy <= SILENCE_ENERGY_EPS:
            continue

        alpha = float(np.dot(e, r)) / ref_energy
        target = alpha * r
        noise = e - target
        target_energy = float(np.dot(target, target))
        noise_energy = float(np.dot(noise, noise))

        if noise_energy <= SILENCE_ENERGY_EPS:
            scores[idx] = np.inf
        elif target_energy <= SILENCE_ENERGY_EPS:
            scores[idx] = -np.inf
        else:
            scores[idx] = 10.0 * np.log10(target_energy / noise_energy)
    return scores


def compute_si_sdr(
    reference: np.ndarray,
    estimate: np.ndarray,
    sample_rate: int,
    win_s: float = 1.0,
    hop_s: float = 1.0,
) -> float:
    """Mediana SI-SDR (dB) po oknach 1-sekundowych dla pojedynczego stemu."""
    win = max(1, round(win_s * sample_rate))
    hop = max(1, round(hop_s * sample_rate))
    return _safe_nanmedian(compute_si_sdr_frames(reference, estimate, win=win, hop=hop))


def evaluate_estimates(
    track,
    estimates: Mapping[str, np.ndarray],
) -> dict[str, dict[str, float]]:
    """Liczy SDR, SIR, SAR, ISR (museval) oraz SI-SDR dla wszystkich podanych stemów utworu.

    estimates mapuje nazwę celu MUSDB18 -> tablicę o kształcie (kanały, próbki).
    """
    # museval oczekuje kształtu (próbki, kanały) i sam wyrównuje długość estymaty do referencji
    museval_estimates = {name: np.asarray(audio).T for name, audio in estimates.items()}
    store = museval.eval_mus_track(track, museval_estimates)

    results: dict[str, dict[str, float]] = {}
    for target in store.scores["targets"]:
        name = target["name"]
        metrics: dict[str, float] = {}
        for metric in BSS_METRICS:
            values = [
                float("nan")
                if frame["metrics"][metric] is None
                else float(frame["metrics"][metric])
                for frame in target["frames"]
            ]
            metrics[metric] = _safe_nanmedian(values)
        ref = track.targets[name].audio.T
        metrics["SI_SDR"] = compute_si_sdr(ref, estimates[name], track.rate)
        results[name] = metrics
    return results
