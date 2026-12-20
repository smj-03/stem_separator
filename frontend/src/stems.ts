// Kolory i kolejność stemów w mikserze (wspólne dla wszystkich modeli)

import type { CSSProperties } from "react";

// vocals i bass to kolory logo, piano to rozjaśniony fiolet logo; tekst na wszystkich jest czarny
const STEM_COLORS: Record<string, string> = {
  vocals: "#d971a8",
  drums: "#4794b2",
  bass: "#31ba8a",
  guitar: "#e8945a",
  piano: "#8b7cc4",
  other: "#e8c547",
  accompaniment: "#e8c547", // Spleeter 2 stems: wszystko poza wokalem, więc kolor jak other
};

const STEM_ORDER = ["vocals", "drums", "bass", "guitar", "piano", "other"];

// Kolor stemu jako zmienna CSS --stem, z której korzystają style elementów
export const stemStyle = (stem: string) =>
  ({ "--stem": STEM_COLORS[stem] ?? "#b4b4b4" }) as CSSProperties;

export function sortStems(stems: string[]): string[] {
  const rank = (s: string) => {
    const i = STEM_ORDER.indexOf(s);
    return i === -1 ? STEM_ORDER.length : i;
  };
  return [...stems].sort((a, b) => rank(a) - rank(b));
}
