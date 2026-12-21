"""Dataset PyTorch dla MUSDB18-HQ (2 stemy: vocals i accompaniment) z losowym miksowaniem."""

from dataclasses import dataclass
from pathlib import Path
import random

import musdb
import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset

# Próg RMS dla wykrywania ciszy w partii wokalu (żeby model częściej widział aktywny śpiew)
VOCAL_ACTIVE_RMS = 1e-3


@dataclass(frozen=True)
class TrackEntry:
    """Metadane utworu MUSDB18-HQ bez wczytywania całego WAV-a do pamięci RAM."""

    name: str
    track_dir: Path
    num_frames: int
    sample_rate: int


def discover_tracks(
    root: Path,
    subset: str = "train",
    split: str | None = None,
) -> list[TrackEntry]:
    """Zwraca listę utworów zgodnie z oficjalnym podziałem MUSDB18 (86 train / 14 valid / 50 test)."""
    db = musdb.DB(root=str(root), is_wav=True, subsets=subset, split=split)
    entries: list[TrackEntry] = []
    for track in sorted(db.tracks, key=lambda t: t.name):
        track_dir = Path(track.path).parent
        info = sf.info(track_dir / "mixture.wav")
        entries.append(
            TrackEntry(
                name=track.name,
                track_dir=track_dir,
                num_frames=info.frames,
                sample_rate=info.samplerate,
            )
        )
    if not entries:
        raise FileNotFoundError(
            f"No MUSDB18-HQ tracks found in {root} (subset={subset!r}, split={split!r})"
        )
    return entries


def _read_wav_chunk(path: Path, start: int, frames: int) -> np.ndarray:
    """Czyta fragment WAV jako stereo float32 (2, frames) bez dekodowania całego pliku."""
    audio, _ = sf.read(path, start=start, frames=frames, dtype="float32", always_2d=True)
    # Transpozycja do (kanały, próbki) i konwersja mono -> stereo w razie potrzeby
    wav = audio.T
    if wav.shape[0] == 1:
        wav = np.repeat(wav, 2, axis=0)
    elif wav.shape[0] > 2:
        wav = wav[:2]
    if wav.shape[1] < frames:
        wav = np.pad(wav, ((0, 0), (0, frames - wav.shape[1])), mode="constant")
    return np.ascontiguousarray(wav, dtype=np.float32)


def _read_pair(track_dir: Path, start: int, frames: int) -> tuple[np.ndarray, np.ndarray]:
    """Zwraca (vocals, accompaniment) dla danego fragmentu; accompaniment = mixture - vocals."""
    mix = _read_wav_chunk(track_dir / "mixture.wav", start, frames)
    vocals = _read_wav_chunk(track_dir / "vocals.wav", start, frames)
    return vocals, mix - vocals


class VocalSeparationDataset(Dataset):
    """Dataset fragmentów (mix, [vocals, accompaniment]) z augmentacją dla zbioru treningowego.

    W trybie treningowym (`augment=True`) losuje fragmenty, z prawdopodobieństwem `remix_prob`
    łączy wokal z jednego utworu z akompaniamentem z innego, losuje wzmocnienie i zamianę kanałów.
    W trybie walidacyjnym (`augment=False`) zwraca deterministyczną siatkę fragmentów.
    """

    def __init__(
        self,
        tracks: list[TrackEntry],
        *,
        chunk_s: float = 4.0,
        sample_rate: int = 44100,
        augment: bool = True,
        samples_per_epoch: int = 1600,
        chunks_per_track: int = 4,
        remix_prob: float = 0.5,
        gain_range: tuple[float, float] = (0.5, 1.25),
    ) -> None:
        if not tracks:
            raise ValueError("tracks cannot be empty")
        bad_sr = [t.sample_rate for t in tracks if t.sample_rate != sample_rate]
        if bad_sr:
            raise ValueError(f"Expected {sample_rate} Hz tracks, found {bad_sr[0]} Hz")

        self.tracks = tracks
        self.sample_rate = sample_rate
        self.chunk_samples = max(1, round(chunk_s * sample_rate))
        self.augment = augment
        self.samples_per_epoch = samples_per_epoch
        self.remix_prob = remix_prob
        self.gain_range = gain_range

        self._val_plan: list[tuple[TrackEntry, int]] = []
        if not augment:
            for entry in tracks:
                max_start = max(0, entry.num_frames - self.chunk_samples)
                if chunks_per_track <= 1 or max_start == 0:
                    starts = [max_start // 2]
                else:
                    # Pomijamy pierwsze i ostatnie 5% utworu (często cisza na początku/końcu)
                    lo = min(max_start, int(0.05 * entry.num_frames))
                    hi = max(lo, max_start - int(0.05 * entry.num_frames))
                    starts = np.linspace(lo, hi, chunks_per_track, dtype=int).tolist()
                self._val_plan.extend((entry, s) for s in starts)

    def __len__(self) -> int:
        return self.samples_per_epoch if self.augment else len(self._val_plan)

    def _random_start(self, entry: TrackEntry) -> int:
        max_start = max(0, entry.num_frames - self.chunk_samples)
        return random.randint(0, max_start) if max_start > 0 else 0

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.augment:
            entry, start = self._val_plan[idx]
            vocals, acc = _read_pair(entry.track_dir, start, self.chunk_samples)
            mix = vocals + acc
            target = np.stack([vocals, acc], axis=0)
            return torch.from_numpy(mix), torch.from_numpy(target)

        # W 70% przypadków próbujemy do 3 razy trafić fragment z aktywnym wokalem;
        # pozostałe 30% zostawia naturalne fragmenty instrumentalne (uczy ciszy w wokalu).
        prefer_active = random.random() < 0.7
        voc_track = random.choice(self.tracks)
        voc_start = self._random_start(voc_track)
        vocals, acc = _read_pair(voc_track.track_dir, voc_start, self.chunk_samples)
        if prefer_active:
            for _ in range(2):
                if float(np.sqrt(np.mean(vocals * vocals))) >= VOCAL_ACTIVE_RMS:
                    break
                voc_track = random.choice(self.tracks)
                voc_start = self._random_start(voc_track)
                vocals, acc = _read_pair(voc_track.track_dir, voc_start, self.chunk_samples)

        if len(self.tracks) > 1 and random.random() < self.remix_prob:
            acc_track = random.choice(self.tracks)
            acc_start = self._random_start(acc_track)
            _, acc = _read_pair(acc_track.track_dir, acc_start, self.chunk_samples)

        lo, hi = self.gain_range
        vocals = vocals * random.uniform(lo, hi)
        acc = acc * random.uniform(lo, hi)

        if random.random() < 0.5:
            vocals = vocals[::-1].copy()
            acc = acc[::-1].copy()

        mix = vocals + acc
        peak = float(np.max(np.abs(mix)))
        if peak > 1.0:
            scale = 1.0 / peak
            mix = mix * scale
            vocals = vocals * scale
            acc = acc * scale

        target = np.stack([vocals, acc], axis=0)
        return torch.from_numpy(mix), torch.from_numpy(target)
