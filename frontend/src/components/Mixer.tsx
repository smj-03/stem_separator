import { useCallback, useEffect, useMemo, useState, type CSSProperties } from "react";

import { stemUrl, type Job } from "../api";
import { loadMixer, type LoadProgress, type MixerEngine } from "../audio/engine";
import { formatBytes, formatTime } from "../format";
import { sortStems, stemStyle } from "../stems";
import { DownloadIcon, PauseIcon, PlayIcon, StopIcon, VolumeIcon } from "./icons";
import { Waveform } from "./Waveform";

interface Channel {
  volume: number;
  muted: boolean;
  solo: boolean;
}

const DEFAULT_CHANNEL: Channel = { volume: 1, muted: false, solo: false };

// Słupki przebiegu są czarne na tle w kolorze stemu, jak klipy w aranżacji Abletona
const WAVE_COLOR = "#000";

// Stem słychać, gdy nie jest wyciszony i (nikt nie ma solo albo on sam ma solo)
const isAudible = (channel: Channel, anySolo: boolean) =>
  !channel.muted && (!anySolo || channel.solo);

// Komponent montowany z key={job.id}, więc zmiana zadania zawsze zaczyna od czystego stanu
export function Mixer({ job }: { job: Job }) {
  const [engine, setEngine] = useState<MixerEngine | null>(null);
  const [loadProgress, setLoadProgress] = useState<LoadProgress>({ loaded: 0, total: 0 });
  const [error, setError] = useState<string | null>(null);
  const [retryCount, setRetryCount] = useState(0);
  const [channels, setChannels] = useState<Channel[]>([]);
  const [master, setMaster] = useState(1);
  const [playing, setPlaying] = useState(false);
  const [position, setPosition] = useState(0);

  // Lista z API jest odświeżana co kilka sekund (nowa tablica), więc zależymy od treści
  const stemsKey = job.stems.join(",");

  useEffect(() => {
    const stems = stemsKey ? sortStems(stemsKey.split(",")) : [];
    if (stems.length === 0) {
      setError("No stems available for this job");
      return;
    }

    const controller = new AbortController();
    let loaded: MixerEngine | null = null;
    let lastPercent = -1;
    setError(null);
    setLoadProgress({ loaded: 0, total: 0 });

    loadMixer(
      job.id,
      stems.map((name) => ({ name, url: stemUrl(job.id, name) })),
      job.sample_rate,
      controller.signal,
      (p) => {
        // Pliki przychodzą kawałkami po kilkadziesiąt KB: odświeżamy widok co 1%
        const percent = p.total ? Math.floor((p.loaded / p.total) * 100) : 0;
        if (percent !== lastPercent) {
          lastPercent = percent;
          setLoadProgress(p);
        }
      },
    )
      .then((created) => {
        if (controller.signal.aborted) {
          created.dispose();
          return;
        }
        loaded = created;
        created.onEnded = () => {
          setPlaying(false);
          setPosition(0);
        };
        setChannels(stems.map(() => ({ ...DEFAULT_CHANNEL })));
        setEngine(created);
      })
      .catch((e: unknown) => {
        if (!controller.signal.aborted) setError(e instanceof Error ? e.message : String(e));
      });

    return () => {
      controller.abort();
      loaded?.dispose();
    };
  }, [job.id, job.sample_rate, stemsKey, retryCount]);

  // Głowica: odczyt pozycji z zegara audio co klatkę, tylko podczas odtwarzania
  useEffect(() => {
    if (!engine || !playing) return;
    let frame = 0;
    const tick = () => {
      setPosition(engine.position);
      frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [engine, playing]);

  const anySolo = channels.some((c) => c.solo);

  useEffect(() => {
    if (!engine) return;
    channels.forEach((channel, i) =>
      engine.setTrackGain(i, isAudible(channel, anySolo) ? channel.volume : 0),
    );
  }, [engine, channels, anySolo]);

  useEffect(() => {
    engine?.setMasterGain(master);
  }, [engine, master]);

  const togglePlay = useCallback(() => {
    if (!engine) return;
    if (engine.isPlaying) {
      engine.pause();
      setPosition(engine.position);
      setPlaying(false);
    } else {
      void engine.play().then(() => setPlaying(engine.isPlaying));
    }
  }, [engine]);

  // Stop jak w Abletonie: zatrzymuje odtwarzanie i wraca na początek utworu
  const stop = useCallback(() => {
    if (!engine) return;
    engine.pause();
    engine.seek(0);
    setPlaying(false);
    setPosition(0);
  }, [engine]);

  const seek = useCallback(
    (seconds: number) => {
      if (!engine) return;
      engine.seek(seconds);
      setPosition(engine.position);
    },
    [engine],
  );

  // Spacja = play/pauza, chyba że użytkownik pisze w polu albo ma fokus na przycisku
  // (wtedy spacja i tak "klika" ten przycisk)
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.code !== "Space" || e.repeat) return;
      const target = e.target;
      if (
        target instanceof Element &&
        target.closest(
          "input:not([type=range]), textarea, select, button, a, [role=button], [contenteditable]",
        )
      ) {
        return;
      }
      e.preventDefault();
      togglePlay();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [togglePlay]);

  // Wspólna skala przebiegów: najgłośniejszy stem wypełnia całą wysokość
  const scale = useMemo(() => {
    let max = 0;
    for (const track of engine?.tracks ?? []) {
      for (const v of track.peaks) max = Math.max(max, v);
    }
    return max || 1;
  }, [engine]);

  const updateChannel = (index: number, change: Partial<Channel>) =>
    setChannels((prev) => prev.map((c, i) => (i === index ? { ...c, ...change } : c)));

  const resetMix = () => {
    setChannels((prev) => prev.map(() => ({ ...DEFAULT_CHANNEL })));
    setMaster(1);
  };

  if (error) {
    return (
      <div className="panel status-panel">
        <p className="form-error">Could not load the stems: {error}</p>
        <div>
          <button type="button" className="btn btn-ghost" onClick={() => setRetryCount((n) => n + 1)}>
            Retry
          </button>
        </div>
      </div>
    );
  }

  if (!engine) {
    const fraction = loadProgress.total ? loadProgress.loaded / loadProgress.total : 0;
    return (
      <div className="panel mixer-loading">
        <p>
          Loading {job.stems.length} stems… {Math.round(fraction * 100)}%
          {loadProgress.total > 0 && (
            <span className="muted">
              {" "}
              ({formatBytes(loadProgress.loaded)} of {formatBytes(loadProgress.total)})
            </span>
          )}
        </p>
        <div className={`progress${loadProgress.total ? "" : " indeterminate"}`}>
          <div className="progress-bar" style={{ width: `${fraction * 100}%` }} />
        </div>
      </div>
    );
  }

  const duration = engine.duration;
  const fraction = duration ? position / duration : 0;

  return (
    <div className="panel mixer">
      <div className="transport">
        <div className="transport-head">
          <button
            type="button"
            className={`transport-btn${playing ? " playing" : ""}`}
            onClick={togglePlay}
            aria-label={playing ? "Pause" : "Play"}
          >
            {playing ? <PauseIcon size={16} /> : <PlayIcon size={16} />}
          </button>
          <button
            type="button"
            className="transport-btn"
            onClick={stop}
            aria-label="Stop"
            title="Stop and go back to the start"
          >
            <StopIcon size={16} />
          </button>
          <span className="time">
            {formatTime(position)}
            <span className="muted"> / {formatTime(duration)}</span>
          </span>
        </div>
        <input
          type="range"
          className="seek"
          aria-label="Position"
          min={0}
          max={duration}
          step={0.01}
          value={position}
          onChange={(e) => seek(Number(e.target.value))}
          style={{ "--fill": `${fraction * 100}%` } as CSSProperties}
        />
        <label className="master" title="Master volume">
          <VolumeIcon size={18} />
          <input
            type="range"
            aria-label="Master volume"
            min={0}
            max={1}
            step={0.01}
            value={master}
            onChange={(e) => setMaster(Number(e.target.value))}
            style={{ "--fill": `${master * 100}%` } as CSSProperties}
          />
        </label>
        <button type="button" className="btn btn-ghost" onClick={resetMix}>
          Reset mix
        </button>
      </div>

      <div className="tracks">
        {engine.tracks.map((track, i) => {
          const channel = channels[i] ?? DEFAULT_CHANNEL;
          const audible = isAudible(channel, anySolo);
          return (
            <div
              key={track.name}
              className={`track${audible ? "" : " silent"}`}
              style={stemStyle(track.name)}
            >
              <div className="track-strip">
                <div className="track-name">{track.name}</div>
                <div className="track-controls">
                  <button
                    type="button"
                    className={`toggle mute${channel.muted ? " on" : ""}`}
                    aria-pressed={channel.muted}
                    title="Mute"
                    onClick={() => updateChannel(i, { muted: !channel.muted })}
                  >
                    M
                  </button>
                  <button
                    type="button"
                    className={`toggle solo${channel.solo ? " on" : ""}`}
                    aria-pressed={channel.solo}
                    title="Solo"
                    onClick={() => updateChannel(i, { solo: !channel.solo })}
                  >
                    S
                  </button>
                  <input
                    type="range"
                    className="volume"
                    aria-label={`${track.name} volume`}
                    min={0}
                    max={1}
                    step={0.01}
                    value={channel.volume}
                    onChange={(e) => updateChannel(i, { volume: Number(e.target.value) })}
                    style={{ "--fill": `${channel.volume * 100}%` } as CSSProperties}
                  />
                  <a
                    className="icon-btn"
                    href={stemUrl(job.id, track.name, true)}
                    title={`Download ${track.name} (WAV)`}
                    aria-label={`Download ${track.name}`}
                  >
                    <DownloadIcon size={16} />
                  </a>
                </div>
              </div>
              <Waveform
                peaks={track.peaks}
                scale={scale}
                color={WAVE_COLOR}
                progress={fraction}
                onSeek={(f) => seek(f * duration)}
              />
            </div>
          );
        })}
      </div>

      <p className="hint">
        Space to Play/Pause · Click or Drag a waveform to seek · M Mutes, S Solos
      </p>
    </div>
  );
}
