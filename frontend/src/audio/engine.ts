// Silnik miksera na Web Audio API.
//
// Wszystkie stemy są w pełni dekodowane do AudioBufferów i startowane w tym samym momencie
// zegara AudioContext, więc grają idealnie równo (co do próbki). Przy osobnych elementach
// <audio> drobne przesunięcia między ścieżkami dawałyby słyszalne fazowanie.
//
// Graf: AudioBufferSourceNode (jeden na stem) -> GainNode stemu -> GainNode master -> wyjście

import { readCachedStem, storeStem } from "./stemCache";

export interface StemTrack {
  name: string;
  buffer: AudioBuffer;
  peaks: Float32Array; // obwiednia do rysowania przebiegu, wartości 0-1
}

const PEAK_COUNT = 2400;
// Krótkie opóźnienie startu, żeby wszystkie źródła zdążyły się zaplanować na ten sam moment
const START_DELAY_S = 0.03;
// Stała czasowa zmian głośności: bez trzasków przy mute/solo
const GAIN_SMOOTHING_S = 0.015;

export class MixerEngine {
  readonly duration: number;
  private master: GainNode;
  private gains: GainNode[];
  private sources: AudioBufferSourceNode[] = [];
  private startTime = 0; // czas zegara AudioContext, w którym zagrała pozycja startOffset
  private startOffset = 0;
  private playing = false;
  onEnded: (() => void) | null = null;

  constructor(
    private readonly ctx: AudioContext,
    readonly tracks: StemTrack[],
  ) {
    this.duration = Math.max(...tracks.map((t) => t.buffer.duration));
    this.master = ctx.createGain();
    this.master.connect(ctx.destination);
    this.gains = tracks.map(() => {
      const gain = ctx.createGain();
      gain.connect(this.master);
      return gain;
    });
  }

  get isPlaying(): boolean {
    return this.playing;
  }

  get position(): number {
    if (!this.playing) return this.startOffset;
    const t = this.startOffset + this.ctx.currentTime - this.startTime;
    return Math.min(Math.max(t, 0), this.duration);
  }

  play(): void {
    if (this.playing) return;
    // Kontekst utworzony przed kliknięciem użytkownika startuje wstrzymany (polityka autoplay)
    void this.ctx.resume();
    if (this.startOffset >= this.duration - 0.01) this.startOffset = 0;
    this.startSources();
  }

  pause(): void {
    if (!this.playing) return;
    this.startOffset = this.position;
    this.stopSources();
  }

  seek(seconds: number): void {
    const wasPlaying = this.playing;
    if (wasPlaying) this.stopSources();
    this.startOffset = Math.min(Math.max(seconds, 0), this.duration);
    if (wasPlaying) this.startSources();
  }

  setTrackGain(index: number, value: number): void {
    this.gains[index]?.gain.setTargetAtTime(value, this.ctx.currentTime, GAIN_SMOOTHING_S);
  }

  setMasterGain(value: number): void {
    this.master.gain.setTargetAtTime(value, this.ctx.currentTime, GAIN_SMOOTHING_S);
  }

  dispose(): void {
    this.stopSources();
    this.onEnded = null;
    void this.ctx.close();
  }

  private startSources(): void {
    const when = this.ctx.currentTime + START_DELAY_S;
    this.sources = this.tracks.map((track, i) => {
      const source = this.ctx.createBufferSource();
      source.buffer = track.buffer;
      source.connect(this.gains[i]);
      source.start(when, this.startOffset);
      return source;
    });
    // Koniec utworu wykrywamy na najdłuższym źródle; stopSources() zdejmuje ten handler,
    // więc ręczne zatrzymanie (pauza, przewijanie) nie jest traktowane jak koniec.
    const longest = this.sources.reduce((a, b) =>
      (b.buffer?.duration ?? 0) > (a.buffer?.duration ?? 0) ? b : a,
    );
    longest.onended = () => {
      this.stopSources();
      this.startOffset = 0;
      this.onEnded?.();
    };
    this.startTime = when;
    this.playing = true;
  }

  private stopSources(): void {
    for (const source of this.sources) {
      source.onended = null;
      try {
        source.stop();
      } catch {
        // Źródło mogło się już zakończyć samo
      }
      source.disconnect();
    }
    this.sources = [];
    this.playing = false;
  }
}

export interface LoadProgress {
  loaded: number;
  total: number;
}

// Pobiera (albo czyta z cache) i dekoduje wszystkie stemy, raportując łączny postęp
export async function loadMixer(
  jobId: string,
  stems: { name: string; url: string }[],
  sampleRate: number | null,
  signal: AbortSignal,
  onProgress: (progress: LoadProgress) => void,
): Promise<MixerEngine> {
  const ctx = createContext(sampleRate);
  try {
    const progress = stems.map(() => ({ loaded: 0, total: 0 }));
    const report = () =>
      onProgress({
        loaded: progress.reduce((sum, p) => sum + p.loaded, 0),
        total: progress.reduce((sum, p) => sum + p.total, 0),
      });

    const buffers = await Promise.all(
      stems.map(async (stem, i) => {
        const data = await loadStem(jobId, stem.url, signal, (loaded, total) => {
          progress[i] = { loaded, total };
          report();
        });
        return ctx.decodeAudioData(data);
      }),
    );
    signal.throwIfAborted();

    const tracks = buffers.map((buffer, i) => ({
      name: stems[i].name,
      buffer,
      peaks: computePeaks(buffer, PEAK_COUNT),
    }));
    return new MixerEngine(ctx, tracks);
  } catch (e) {
    void ctx.close();
    throw e;
  }
}

function createContext(sampleRate: number | null): AudioContext {
  // Kontekst w częstotliwości stemów: decodeAudioData nie musi resamplować (szybciej, dokładniej)
  if (sampleRate) {
    try {
      return new AudioContext({ sampleRate, latencyHint: "playback" });
    } catch {
      // Przeglądarka nie obsługuje tej częstotliwości: zostaje domyślna
    }
  }
  return new AudioContext({ latencyHint: "playback" });
}

async function loadStem(
  jobId: string,
  url: string,
  signal: AbortSignal,
  onProgress: (loaded: number, total: number) => void,
): Promise<ArrayBuffer> {
  const cached = await readCachedStem(jobId, url);
  if (cached) {
    onProgress(cached.byteLength, cached.byteLength);
    return cached;
  }
  const data = await fetchWithProgress(url, signal, onProgress);
  storeStem(jobId, url, data);
  return data;
}

async function fetchWithProgress(
  url: string,
  signal: AbortSignal,
  onProgress: (loaded: number, total: number) => void,
): Promise<ArrayBuffer> {
  const res = await fetch(url, { signal });
  if (!res.ok) throw new Error(`Failed to load ${url} (HTTP ${res.status})`);
  const total = Number(res.headers.get("Content-Length")) || 0;
  if (!res.body) {
    const data = await res.arrayBuffer();
    onProgress(data.byteLength, data.byteLength);
    return data;
  }

  // Stemy mają po kilkadziesiąt MB, więc rezerwujemy bufor od razu na cały plik
  // zamiast sklejać kawałki (to podwoiłoby chwilowe zużycie pamięci).
  let buffer = new Uint8Array(total || 1024 * 1024);
  let loaded = 0;
  const reader = res.body.getReader();
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (loaded + value.length > buffer.length) {
      const grown = new Uint8Array(Math.max(buffer.length * 2, loaded + value.length));
      grown.set(buffer.subarray(0, loaded));
      buffer = grown;
    }
    buffer.set(value, loaded);
    loaded += value.length;
    onProgress(loaded, Math.max(total, loaded));
  }
  return loaded === buffer.length ? buffer.buffer : buffer.slice(0, loaded).buffer;
}

// Obwiednia sygnału: maksimum |próbki| (po wszystkich kanałach) w każdym z count przedziałów
function computePeaks(buffer: AudioBuffer, count: number): Float32Array {
  const peaks = new Float32Array(count);
  const channels = Array.from({ length: buffer.numberOfChannels }, (_, c) =>
    buffer.getChannelData(c),
  );
  const step = buffer.length / count;
  for (let i = 0; i < count; i++) {
    const start = Math.floor(i * step);
    const end = Math.min(Math.floor((i + 1) * step), buffer.length);
    let max = 0;
    for (const data of channels) {
      for (let j = start; j < end; j++) {
        const v = Math.abs(data[j]);
        if (v > max) max = v;
      }
    }
    peaks[i] = max;
  }
  return peaks;
}
