// Kolory i kolejność stemów w mikserze (wspólne dla wszystkich modeli)

import type { CSSProperties } from "react";

// Pierwsze trzy to kolory logo; ink to kolor tekstu na tle stemu (kontrast min. 4.5:1)
const STEM_COLORS: Record<string, { color: string; ink: string }> = {
  vocals: { color: "#d971a8", ink: "#000" },
  drums: { color: "#7665b1", ink: "#fff" },
  bass: { color: "#31ba8a", ink: "#000" },
  guitar: { color: "#e8945a", ink: "#000" },
  piano: { color: "#5da9d8", ink: "#000" },
  other: { color: "#e8c547", ink: "#000" },
};

const FALLBACK = { color: "#b4b4b4", ink: "#000" };

const STEM_ORDER = ["vocals", "drums", "bass", "guitar", "piano", "other"];

// Kolor stemu i tekstu na nim jako zmienne CSS --stem i --stem-ink, z których korzystają style
export function stemStyle(stem: string) {
  const { color, ink } = STEM_COLORS[stem] ?? FALLBACK;
  return { "--stem": color, "--stem-ink": ink } as CSSProperties;
}

export function sortStems(stems: string[]): string[] {
  const rank = (s: string) => {
    const i = STEM_ORDER.indexOf(s);
    return i === -1 ? STEM_ORDER.length : i;
  };
  return [...stems].sort((a, b) => rank(a) - rank(b));
}
