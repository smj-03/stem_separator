import assert from "node:assert/strict";
import { describe, it } from "node:test";

import { baseName, formatBytes, formatDuration, formatTime, formatWhen } from "./format.ts";
import { sortStems } from "./stems.ts";

describe("format helpers", () => {
  it("formats time and guards invalid values", () => {
    assert.equal(formatTime(0), "0:00");
    assert.equal(formatTime(65.9), "1:05");
    assert.equal(formatTime(-5), "0:00");
    assert.equal(formatTime(Number.NaN), "0:00");
  });

  it("formats duration, bytes, timestamps and base names", () => {
    assert.equal(formatDuration(12.34), "12.3 s");
    assert.equal(formatDuration(125), "2:05");
    assert.equal(formatBytes(512 * 1024), "512 KB");
    assert.equal(formatBytes(2.5 * 1024 * 1024), "2.5 MB");
    assert.equal(baseName("My.Song.wav"), "My.Song");
    const now = Date.UTC(2026, 5, 1, 12, 0, 0);
    assert.equal(formatWhen(new Date(now - 10_000).toISOString(), now), "just now");
    assert.match(formatWhen(new Date(now - 5 * 60_000).toISOString(), now), /5 minutes ago/);
  });

  it("sorts known stems in mixer order with unknowns at the end", () => {
    assert.deepEqual(sortStems(["other", "extra", "bass", "vocals", "drums"]), [
      "vocals",
      "drums",
      "bass",
      "other",
      "extra",
    ]);
  });
});
