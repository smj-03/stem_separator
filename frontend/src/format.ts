// Formatowanie wartości wyświetlanych w interfejsie

export function formatTime(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) seconds = 0;
  const m = Math.floor(seconds / 60);
  const s = Math.floor(seconds % 60);
  return `${m}:${s.toString().padStart(2, "0")}`;
}

export function formatDuration(seconds: number): string {
  if (seconds < 60) return `${seconds.toFixed(1)} s`;
  return formatTime(seconds);
}

export function formatBytes(bytes: number): string {
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

const relative = new Intl.RelativeTimeFormat("en", { numeric: "auto" });
const absolute = new Intl.DateTimeFormat("en", { dateStyle: "medium", timeStyle: "short" });

export function formatWhen(iso: string, now = Date.now()): string {
  const date = new Date(iso);
  const diffS = (date.getTime() - now) / 1000;
  if (Math.abs(diffS) < 45) return "just now";
  if (Math.abs(diffS) < 3600) return relative.format(Math.round(diffS / 60), "minute");
  if (Math.abs(diffS) < 86400) return relative.format(Math.round(diffS / 3600), "hour");
  return absolute.format(date);
}

// Plik bez rozszerzenia, np. "Song.mp3" -> "Song"
export const baseName = (filename: string) => filename.replace(/\.[^.]+$/, "");
