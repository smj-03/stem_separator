import { memo, useEffect, useRef, useState, type PointerEvent } from "react";

interface Props {
  peaks: Float32Array;
  scale: number; // wspólna skala dla wszystkich stemów: zachowuje różnice głośności między nimi
  color: string;
  progress: number; // 0-1, pozycja odtwarzania
  onSeek: (fraction: number) => void;
}

const BAR_WIDTH = 2;
const BAR_GAP = 1;
// Odstęp od krawędzi: bez niego skrajne słupki zlewają się z czarnymi obramowaniami
// i wyglądają na szersze od pozostałych
const EDGE_PAD = BAR_GAP;

// Przebieg rysujemy raz (przy zmianie rozmiaru), a zagraną część nakładamy zwykłym
// elementem HTML, żeby nie przerysowywać canvasa 60 razy na sekundę. Pozycję pokazuje
// sama granica zacienionej części, bez osobnej linii głowicy.
export function Waveform({ peaks, scale, color, progress, onSeek }: Props) {
  const percent = `${Math.min(Math.max(progress, 0), 1) * 100}%`;

  function seek(e: PointerEvent<HTMLDivElement>) {
    const rect = e.currentTarget.getBoundingClientRect();
    onSeek(Math.min(Math.max((e.clientX - rect.left) / rect.width, 0), 1));
  }

  return (
    <div
      className="waveform"
      onPointerDown={(e) => {
        e.currentTarget.setPointerCapture(e.pointerId);
        seek(e);
      }}
      onPointerMove={(e) => {
        if (e.currentTarget.hasPointerCapture(e.pointerId)) seek(e);
      }}
    >
      <WaveCanvas peaks={peaks} scale={scale} color={color} />
      <div className="waveform-played" style={{ width: percent }} />
    </div>
  );
}

const WaveCanvas = memo(function WaveCanvas({
  peaks,
  scale,
  color,
}: Pick<Props, "peaks" | "scale" | "color">) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [size, setSize] = useState({ width: 0, height: 0 });

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const observer = new ResizeObserver(([entry]) => {
      const { width, height } = entry.contentRect;
      setSize({ width: Math.round(width), height: Math.round(height) });
    });
    observer.observe(canvas);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext("2d");
    if (!canvas || !ctx || !size.width || !size.height) return;

    // Rozdzielczość canvasa w pikselach fizycznych, żeby przebieg był ostry na ekranach Retina
    const dpr = window.devicePixelRatio || 1;
    canvas.width = size.width * dpr;
    canvas.height = size.height * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, size.width, size.height);
    ctx.fillStyle = color;

    // Słupki wyśrodkowane w obszarze bez marginesów, więc odstęp z obu stron jest równy
    const area = size.width - 2 * EDGE_PAD;
    const bars = Math.floor((area + BAR_GAP) / (BAR_WIDTH + BAR_GAP));
    const offset = EDGE_PAD + Math.floor((area - (bars * (BAR_WIDTH + BAR_GAP) - BAR_GAP)) / 2);
    const mid = size.height / 2;
    for (let i = 0; i < bars; i++) {
      // Każdy słupek to maksimum z odpowiadającego mu fragmentu obwiedni
      const start = Math.floor((i / bars) * peaks.length);
      const end = Math.max(Math.floor(((i + 1) / bars) * peaks.length), start + 1);
      let max = 0;
      for (let j = start; j < end; j++) max = Math.max(max, peaks[j]);
      const h = Math.max((max / scale) * mid * 0.95, 0.75);
      ctx.fillRect(offset + i * (BAR_WIDTH + BAR_GAP), mid - h, BAR_WIDTH, h * 2);
    }
  }, [peaks, scale, color, size]);

  return <canvas ref={canvasRef} className="waveform-canvas" />;
});
