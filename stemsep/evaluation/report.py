"""Agregacja wyników ewaluacji wielu modeli: tabele CSV/Markdown i wykresy porównawcze."""

from pathlib import Path

import numpy as np
import pandas as pd

from stemsep.evaluation.metrics import (
    FOUR_STEM_TARGETS,
    METRICS,
    TWO_STEM_TARGETS,
    EvalMode,
)
from stemsep.evaluation.runner import realtime_factor, summarize_model


def load_results(
    report_dir: Path,
    *,
    mode: EvalMode | None = None,
    subset: str | None = None,
) -> pd.DataFrame:
    """Wczytuje wszystkie pliki eval_*.csv z podanego katalogu w jedną ramkę danych."""
    if not report_dir.is_dir():
        raise FileNotFoundError(f"Report directory does not exist: {report_dir}")

    if subset is None:
        files = sorted(report_dir.glob("eval_*.csv"))
    else:
        files = sorted(
            {
                *report_dir.glob(f"eval_*_{subset}.csv"),
                *report_dir.glob(f"eval_*_{subset}_*.csv"),
            }
        )

    if not files:
        raise FileNotFoundError(f"No evaluation CSV files found in {report_dir}")

    frames = [pd.read_csv(path) for path in files]
    df = pd.concat(frames, ignore_index=True)

    # Wsteczna kompatybilność: gdyby plik CSV nie miał kolumny mode, wnioskujemy ją ze stemów
    if "mode" not in df.columns:
        df["mode"] = np.where(df["target"] == "accompaniment", "2stems", "4stems")

    if mode is not None:
        df = df.loc[df["mode"] == mode].copy()
        if df.empty:
            raise FileNotFoundError(f"No evaluation rows for mode={mode!r} in {report_dir}")

    # Jeśli ten sam (model, mode, track, target) pojawił się w kilku plikach, bierzemy najnowszy
    df = df.drop_duplicates(subset=["model", "mode", "track", "target"], keep="last")
    return df.reset_index(drop=True)


def _target_order(df: pd.DataFrame) -> list[str]:
    present = list(df["target"].unique())
    canonical = [t for t in (*FOUR_STEM_TARGETS, *TWO_STEM_TARGETS) if t in present]
    extras = [t for t in present if t not in canonical]
    # Zachowujemy unikalność (vocals jest w obu krotkach)
    seen: set[str] = set()
    ordered: list[str] = []
    for name in canonical + extras:
        if name not in seen:
            seen.add(name)
            ordered.append(name)
    return ordered


def comparison_table(df: pd.DataFrame) -> pd.DataFrame:
    """Buduje tabelę porównawczą modeli dla jednego trybu (4stems albo 2stems).

    Zgodnie z SiSEC18 najpierw liczymy medianę po utworach osobno dla każdego stemu,
    a następnie średnią po stemach (mean_SDR itd.). Modele są sortowane malejąco po mean_SDR.
    """
    targets = _target_order(df)
    rows: list[dict] = []

    for model_name, group in df.groupby("model", sort=True):
        summary = summarize_model(group)
        per_track = group.drop_duplicates("track")

        device = (
            str(per_track["device"].dropna().iloc[0])
            if "device" in per_track.columns and per_track["device"].notna().any()
            else "unknown"
        )
        peak_ram = (
            float(per_track["peak_ram_mb"].max())
            if "peak_ram_mb" in per_track.columns and per_track["peak_ram_mb"].notna().any()
            else float("nan")
        )
        peak_vram = (
            float(per_track["peak_vram_mb"].max())
            if "peak_vram_mb" in per_track.columns and per_track["peak_vram_mb"].notna().any()
            else float("nan")
        )

        row: dict = {
            "model": model_name,
            "tracks": int(per_track["track"].nunique()),
            "device": device,
        }
        for target in targets:
            row[f"SDR_{target}"] = (
                float(summary.loc[target, "SDR"]) if target in summary.index else float("nan")
            )
        for metric in METRICS:
            row[f"mean_{metric}"] = (
                float(summary.loc["average", metric])
                if metric in summary.columns
                else float("nan")
            )
        row["rtf"] = realtime_factor(group)
        row["mean_separation_s"] = float(per_track["separation_s"].mean())
        row["peak_ram_mb"] = peak_ram
        row["peak_vram_mb"] = peak_vram
        rows.append(row)

    table = pd.DataFrame(rows)
    return table.sort_values("mean_SDR", ascending=False, na_position="last").reset_index(
        drop=True
    )


def _fmt(value: float, digits: int = 2) -> str:
    if pd.isna(value):
        return "—"
    return f"{float(value):.{digits}f}"


def _markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def render_markdown(summary: pd.DataFrame, mode: str) -> str:
    """Formatuje tabelę porównawczą jako gotowy raport Markdown (do dokumentacji i pracy)."""
    sdr_cols = [c for c in summary.columns if c.startswith("SDR_")]
    stems = [c.removeprefix("SDR_") for c in sdr_cols]

    # Tabela 1: SDR po ścieżkach
    t1_headers = ["Model", *[f"SDR {s} (dB)" for s in stems], "Średni SDR (dB)"]
    t1_rows = [
        [
            str(r["model"]),
            *[_fmt(r[col], 2) for col in sdr_cols],
            _fmt(r["mean_SDR"], 2),
        ]
        for _, r in summary.iterrows()
    ]

    # Tabela 2: Wszystkie metryki uśrednione po ścieżkach
    t2_headers = ["Model", "SDR (dB)", "SIR (dB)", "SAR (dB)", "ISR (dB)", "SI-SDR (dB)"]
    t2_rows = [
        [
            str(r["model"]),
            _fmt(r.get("mean_SDR", float("nan")), 2),
            _fmt(r.get("mean_SIR", float("nan")), 2),
            _fmt(r.get("mean_SAR", float("nan")), 2),
            _fmt(r.get("mean_ISR", float("nan")), 2),
            _fmt(r.get("mean_SI_SDR", float("nan")), 2),
        ]
        for _, r in summary.iterrows()
    ]

    # Tabela 3: Czas i zużycie zasobów
    t3_headers = [
        "Model",
        "Urządzenie",
        "Utwory",
        "RTF",
        "Śr. czas / utwór (s)",
        "Szczyt RAM (MB)",
        "Szczyt VRAM (MB)",
    ]
    t3_rows = [
        [
            str(r["model"]),
            str(r["device"]),
            str(int(r["tracks"])),
            _fmt(r["rtf"], 3),
            _fmt(r["mean_separation_s"], 1),
            _fmt(r["peak_ram_mb"], 0),
            _fmt(r["peak_vram_mb"], 0),
        ]
        for _, r in summary.iterrows()
    ]

    return "\n\n".join(
        [
            f"# Porównanie modeli separacji ({mode})",
            "## Mediana SDR dla poszczególnych ścieżek (MUSDB18-HQ)",
            _markdown_table(t1_headers, t1_rows),
            "## Średnie metryki jakości (mediana po utworach, średnia po ścieżkach)",
            _markdown_table(t2_headers, t2_rows),
            "## Wydajność i zużycie zasobów",
            _markdown_table(t3_headers, t3_rows),
            "",
        ]
    )


def generate_charts(
    summary: pd.DataFrame,
    figures_dir: Path,
    *,
    mode: str,
) -> list[Path]:
    """Generuje wykresy porównawcze PNG (300 DPI) gotowe do wklejenia do pracy."""
    import matplotlib

    # Backend bez okna GUI (bezpieczny na serwerze EC2 i w testach)
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    models = list(summary["model"].astype(str))
    sdr_cols = [c for c in summary.columns if c.startswith("SDR_")]
    stems = [c.removeprefix("SDR_") for c in sdr_cols]

    # 1. Wykres słupkowy: mediana SDR dla każdego stemu
    fig, ax = plt.subplots(figsize=(max(7.5, 1.8 * len(stems) + 0.6 * len(models)), 4.8))
    x = np.arange(len(stems))
    width = 0.8 / max(len(models), 1)
    for idx, (_, row) in enumerate(summary.iterrows()):
        offsets = x + (idx - (len(models) - 1) / 2) * width
        vals = [float(row[col]) if pd.notna(row[col]) else 0.0 for col in sdr_cols]
        bars = ax.bar(offsets, vals, width=width * 0.92, label=str(row["model"]))
        for bar, val in zip(bars, vals):
            ax.annotate(
                f"{val:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2, val),
                xytext=(0, 3 if val >= 0 else -10),
                textcoords="offset points",
                ha="center",
                va="bottom" if val >= 0 else "top",
                fontsize=8,
            )
    ax.set_xticks(x)
    ax.set_xticklabels(stems)
    ax.set_ylabel("Mediana SDR (dB)")
    ax.set_title(f"Jakość separacji (SDR) dla poszczególnych ścieżek ({mode})")
    ax.axhline(0, color="#666666", linewidth=0.8)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(frameon=False)
    fig.tight_layout()
    p1 = figures_dir / f"sdr_by_stem_{mode}.png"
    fig.savefig(p1, dpi=300)
    plt.close(fig)
    saved.append(p1)

    # 2. Wykres słupkowy: SDR / SIR / SAR / SI-SDR (średnie po ścieżkach)
    metric_pairs = [
        ("mean_SDR", "SDR"),
        ("mean_SIR", "SIR"),
        ("mean_SAR", "SAR"),
        ("mean_SI_SDR", "SI-SDR"),
    ]
    available = [(col, label) for col, label in metric_pairs if col in summary.columns]
    if available:
        fig, ax = plt.subplots(figsize=(max(7.5, 1.8 * len(available) + 0.5 * len(models)), 4.8))
        x = np.arange(len(available))
        width = 0.8 / max(len(models), 1)
        for idx, (_, row) in enumerate(summary.iterrows()):
            offsets = x + (idx - (len(models) - 1) / 2) * width
            vals = [float(row[col]) if pd.notna(row[col]) else 0.0 for col, _ in available]
            ax.bar(offsets, vals, width=width * 0.92, label=str(row["model"]))
        ax.set_xticks(x)
        ax.set_xticklabels([label for _, label in available])
        ax.set_ylabel("Wartość (dB)")
        ax.set_title(f"Porównanie metryk jakości separacji ({mode})")
        ax.axhline(0, color="#666666", linewidth=0.8)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(frameon=False)
        fig.tight_layout()
        p2 = figures_dir / f"metrics_comparison_{mode}.png"
        fig.savefig(p2, dpi=300)
        plt.close(fig)
        saved.append(p2)

    # 3. Wykres rozrzutu: średni SDR względem RTF (jakość vs szybkość)
    valid = summary.dropna(subset=["rtf", "mean_SDR"])
    if not valid.empty:
        fig, ax = plt.subplots(figsize=(7.2, 4.8))
        rtfs = valid["rtf"].astype(float).to_numpy()
        sdrs = valid["mean_SDR"].astype(float).to_numpy()
        ax.scatter(rtfs, sdrs, s=90, zorder=3)
        for _, row in valid.iterrows():
            ram_note = f" ({row['peak_ram_mb']:.0f} MB)" if pd.notna(row["peak_ram_mb"]) else ""
            ax.annotate(
                f"{row['model']}{ram_note}",
                xy=(float(row["rtf"]), float(row["mean_SDR"])),
                xytext=(6, 4),
                textcoords="offset points",
                fontsize=9,
            )
        if np.all(rtfs > 0) and (rtfs.max() / max(rtfs.min(), 1e-9)) > 5.0:
            ax.set_xscale("log")
        ax.set_xlabel("Real-Time Factor (RTF = czas separacji / długość utworu, mniej = szybciej)")
        ax.set_ylabel("Średnia mediana SDR (dB)")
        ax.set_title(f"Kompromis jakości i szybkości przetwarzania ({mode})")
        ax.grid(True, linestyle="--", alpha=0.4)
        fig.tight_layout()
        p3 = figures_dir / f"sdr_vs_rtf_{mode}.png"
        fig.savefig(p3, dpi=300)
        plt.close(fig)
        saved.append(p3)

    return saved


def generate_report(
    report_dir: Path,
    *,
    mode: EvalMode | None = None,
    subset: str | None = None,
    charts: bool = True,
) -> dict[str, dict[str, object]]:
    """Generuje tabele CSV/Markdown i opcjonalne wykresy PNG dla wszystkich znalezionych trybów."""
    df = load_results(report_dir, mode=mode, subset=subset)
    modes = [mode] if mode is not None else sorted(df["mode"].astype(str).unique())

    outputs: dict[str, dict[str, object]] = {}
    for current_mode in modes:
        sub = df.loc[df["mode"] == current_mode]
        summary = comparison_table(sub)

        csv_path = report_dir / f"summary_{current_mode}.csv"
        md_path = report_dir / f"summary_{current_mode}.md"
        summary.to_csv(csv_path, index=False)
        md_path.write_text(render_markdown(summary, current_mode), encoding="utf-8")

        figure_paths = (
            generate_charts(summary, report_dir / "figures", mode=current_mode) if charts else []
        )
        outputs[current_mode] = {
            "summary": summary,
            "csv": csv_path,
            "markdown": md_path,
            "figures": figure_paths,
        }
    return outputs
