// Kolory i kolejność stemów w mikserze (wspólne dla wszystkich modeli)

import type { CSSProperties } from "react";

const STEM_COLORS: Record<string, string> = {
  vocals: "#f472b6",
  drums: "#fb923c",
  bass: "#a78bfa",
  guitar: "#facc15",
  piano: "#60a5fa",
  other: "#34d399",
};

const STEM_ORDER = ["vocals", "drums", "bass", "guitar", "piano", "other"];

export const stemColor = (stem: string) => STEM_COLORS[stem] ?? "#94a3b8";

// Kolor stemu jako zmienna CSS --stem, z której korzystają style elementów
export const stemStyle = (stem: string) => ({ "--stem": stemColor(stem) }) as CSSProperties;

export function sortStems(stems: string[]): string[] {
  const rank = (s: string) => {
    const i = STEM_ORDER.indexOf(s);
    return i === -1 ? STEM_ORDER.length : i;
  };
  return [...stems].sort((a, b) => rank(a) - rank(b));
}
