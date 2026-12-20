import assert from "node:assert/strict";
import { afterEach, describe, it } from "node:test";

import { LOGIN_URL } from "../api.ts";
import { loadMixer, MixerEngine, type StemTrack } from "./engine.ts";

class FakeGainParam {
  calls: { value: number; time: number; tc: number }[] = [];
  setTargetAtTime(value: number, time: number, tc: number): void {
    this.calls.push({ value, time, tc });
  }
}

class FakeGainNode {
  gain = new FakeGainParam();
  connect(): void {}
}

class FakeBufferSource {
  buffer: AudioBuffer | null = null;
  onended: (() => void) | null = null;
  started: { when: number; offset: number } | null = null;
  stopped = false;
  connect(): void {}
  disconnect(): void {}
  start(when: number, offset: number): void {
    this.started = { when, offset };
  }
  stop(): void {
    this.stopped = true;
  }
}

class FakeAudioContext {
  state: AudioContextState = "suspended";
  currentTime = 10;
  destination = {};
  closed = false;
  gains: FakeGainNode[] = [];
  sources: FakeBufferSource[] = [];
  resumeGate: Promise<void> | null = null;

  createGain(): FakeGainNode {
    const g = new FakeGainNode();
    this.gains.push(g);
    return g;
  }

  createBufferSource(): FakeBufferSource {
    const s = new FakeBufferSource();
    this.sources.push(s);
    return s;
  }

  async resume(): Promise<void> {
    if (this.resumeGate) await this.resumeGate;
    this.state = "running";
  }

  async close(): Promise<void> {
    this.closed = true;
    this.state = "closed";
  }

  async decodeAudioData(): Promise<AudioBuffer> {
    return makeFakeBuffer(4);
  }
}

function makeFakeBuffer(duration: number): AudioBuffer {
  const data = new Float32Array([0.2, -0.5, 0.8, 0.1]);
  return {
    duration,
    length: data.length,
    numberOfChannels: 1,
    getChannelData: () => data,
  } as unknown as AudioBuffer;
}

function makeTrack(name: string, duration: number): StemTrack {
  return { name, buffer: makeFakeBuffer(duration), peaks: new Float32Array([0.5]) };
}

describe("MixerEngine", () => {
  it("awaits resume before scheduling sources, tracks position, seeks, and handles end", async () => {
    const ctx = new FakeAudioContext();
    let releaseResume!: () => void;
    ctx.resumeGate = new Promise<void>((r) => {
      releaseResume = r;
    });

    const engine = new MixerEngine(ctx as unknown as AudioContext, [
      makeTrack("vocals", 10),
      makeTrack("drums", 12),
    ]);
    assert.equal(engine.duration, 12);

    const playing = engine.play();
    assert.equal(engine.isPlaying, false);
    assert.equal(ctx.sources.length, 0);

    releaseResume();
    await playing;
    assert.equal(engine.isPlaying, true);
    assert.equal(ctx.sources.length, 2);
    assert.equal(ctx.sources[0].started?.when, ctx.sources[1].started?.when);

    ctx.currentTime += 3.03;
    assert.ok(Math.abs(engine.position - 3) < 1e-6);

    engine.pause();
    assert.equal(engine.isPlaying, false);
    assert.ok(Math.abs(engine.position - 3) < 1e-6);

    engine.seek(999);
    assert.equal(engine.position, 12);
    engine.seek(-5);
    assert.equal(engine.position, 0);

    engine.setMasterGain(0.5);
    engine.setTrackGain(1, 0.25);
    assert.equal(ctx.gains[0].gain.calls.at(-1)?.value, 0.5);
    assert.equal(ctx.gains[2].gain.calls.at(-1)?.value, 0.25);

    let ended = false;
    engine.onEnded = () => {
      ended = true;
    };
    await engine.play();
    // Najdłuższe źródło (drums = 12s) dostaje handler onended
    ctx.sources[3].onended?.();
    assert.equal(ended, true);
    assert.equal(engine.isPlaying, false);
    assert.equal(engine.position, 0);

    engine.dispose();
    assert.equal(ctx.closed, true);
  });

  it("cancels pending play if paused or disposed while AudioContext is resuming", async () => {
    const ctx = new FakeAudioContext();
    let releaseResume!: () => void;
    ctx.resumeGate = new Promise<void>((r) => {
      releaseResume = r;
    });

    const engine = new MixerEngine(ctx as unknown as AudioContext, [makeTrack("vocals", 5)]);
    const pending = engine.play();
    engine.dispose();
    releaseResume();
    await pending;

    assert.equal(engine.isPlaying, false);
    assert.equal(ctx.sources.length, 0);
  });

  it("handles empty track list without crashing", async () => {
    const ctx = new FakeAudioContext();
    const engine = new MixerEngine(ctx as unknown as AudioContext, []);
    assert.equal(engine.duration, 0);
    await engine.play();
    assert.equal(engine.isPlaying, false);
  });
});

describe("loadMixer", () => {
  const origAudioContext = globalThis.AudioContext;
  const origFetch = globalThis.fetch;
  const origWindow = globalThis.window;

  afterEach(() => {
    Object.defineProperty(globalThis, "AudioContext", { value: origAudioContext, configurable: true });
    Object.defineProperty(globalThis, "fetch", { value: origFetch, configurable: true });
    Object.defineProperty(globalThis, "window", { value: origWindow, configurable: true });
  });

  it("redirects to login when stem fetch returns 401", async () => {
    const location = { href: "http://localhost:8000/" };
    Object.defineProperty(globalThis, "AudioContext", {
      value: FakeAudioContext,
      configurable: true,
    });
    Object.defineProperty(globalThis, "window", {
      value: { location },
      configurable: true,
    });
    Object.defineProperty(globalThis, "fetch", {
      value: async () => new Response(null, { status: 401 }),
      configurable: true,
    });

    await assert.rejects(
      () =>
        loadMixer(
          "job-1",
          [{ name: "vocals", url: "/api/jobs/job-1/stems/vocals" }],
          44100,
          new AbortController().signal,
          () => {},
        ),
      /Redirecting to login/,
    );
    assert.equal(location.href, LOGIN_URL);
  });
});
